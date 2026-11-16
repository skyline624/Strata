using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Music;

/// <summary>Song generation through the real scheduler and the real FakeEngine process: stages, cancel, variations, scores, playlists, deletion rules, isolation and scopes.</summary>
public sealed class SongApiTests : IDisposable
{
    private const string Lyrics = "[verse]\nNeon rain on the avenue\n[chorus]\nOh oh oh";

    private readonly MusicBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private BrainFactory Factory => _brain.Factory;

    private static async Task<HttpStatusCode> StatusOf(HttpClient client, string url) => (await client.GetAsync(url)).StatusCode;

    private static async Task<bool> StageIs(HttpClient client, Guid taskId, string stage) =>
        (await client.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("stage").GetString() == stage;

    private static Task<JsonElement> StartAsync(HttpClient client, string lyrics = Lyrics, object? extra = null)
    {
        var body = new Dictionary<string, object?> { ["lyrics"] = lyrics, ["style"] = "synth pop, female voice", ["steps"] = 4 };
        foreach (var property in extra?.GetType().GetProperties() ?? [])
        {
            body[property.Name] = property.GetValue(extra);
        }

        return MusicBrain.StartSongAsync(client, body);
    }

    private static async Task<JsonElement> DoneAsync(HttpClient client, string lyrics = Lyrics, object? extra = null) =>
        await MusicBrain.WaitSongAsync(client, (await StartAsync(client, lyrics, extra)).GetProperty("id").GetGuid());

    [Fact]
    public async Task ASongIsMadeThroughTheSchedulerAndImportedIntoTheLibraryAsAudio()
    {
        using var admin = await Factory.AdminAsync();

        var started = await StartAsync(admin, extra: new { steps = 20, cfg = 2, seed = 7, chainOfThought = "melody" });
        Assert.Equal("Queued", started.GetProperty("state").GetString());
        Assert.Equal("fake-music", started.GetProperty("engineId").GetString());
        Assert.Equal("fake-music", started.GetProperty("modelId").GetString());
        Assert.Equal("melody", started.GetProperty("chainOfThought").GetString());
        Assert.Equal(JsonValueKind.Null, started.GetProperty("mediaId").ValueKind);
        Assert.Equal(JsonValueKind.Null, started.GetProperty("parentSongId").ValueKind);
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();

        // the stages of the task are the engine's own, in order, and the bar only goes forward (a short stage can fall between two polls)
        var stages = new List<string>();
        long last = 0;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
            var stage = task.GetProperty("stage").GetString();
            if (stage is not null && stages.LastOrDefault() != stage)
            {
                stages.Add(stage);
            }

            var done = task.GetProperty("progressDone").GetInt64();
            Assert.True(done >= last, $"the bar went back from {last} to {done}");
            last = done;
            return task.GetProperty("state").GetString() == "Succeeded";
        }));
        string[] order = ["queued", "abc", "tokens", "synthesis", "decode", "import", "done"];
        Assert.All(stages, s => Assert.Contains(s, order));
        Assert.Equal(stages.OrderBy(s => Array.IndexOf(order, s)), stages);
        Assert.Contains("synthesis", stages);
        Assert.Equal("done", stages[^1]);

        var done = await MusicBrain.WaitSongAsync(admin, id);
        Assert.Equal(7, done.GetProperty("seed").GetInt64());
        Assert.Equal(20, done.GetProperty("steps").GetInt32());
        Assert.Equal(2, done.GetProperty("cfg").GetDouble());
        Assert.Equal(0.25, done.GetProperty("durationSeconds").GetDouble(), 3);
        Assert.NotEqual(JsonValueKind.Null, done.GetProperty("endedAt").ValueKind);
        // the engine got every setting, and the score it wrote is kept on the song
        var abc = done.GetProperty("abcScore").GetString()!;
        Assert.StartsWith("X:1", abc, StringComparison.Ordinal);
        Assert.Contains("%style=synth pop, female voice", abc, StringComparison.Ordinal);
        Assert.Contains("steps=20 cfg=2 cot=Melody seed=7", abc, StringComparison.Ordinal);

        var mediaId = done.GetProperty("mediaId").GetGuid();
        var media = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{mediaId}/info");
        Assert.Equal("audio", media.GetProperty("kind").GetString());
        Assert.Equal("audio/wav", media.GetProperty("mimeType").GetString());
        Assert.StartsWith("song-", media.GetProperty("originalName").GetString(), StringComparison.Ordinal);
        Assert.Equal("RIFF", System.Text.Encoding.ASCII.GetString((await admin.GetByteArrayAsync($"/api/media/{mediaId}"))[..4]));

        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
        Assert.Equal("music", task.GetProperty("module").GetString());
        Assert.Equal("song", task.GetProperty("kind").GetString());
        Assert.Equal("Batch", task.GetProperty("priority").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        Assert.Contains(mediaId.ToString(), task.GetProperty("resultJson").GetString(), StringComparison.Ordinal);
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.EngineId == "fake-music" && i.ProcessId > 0);
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task AGivenScoreIsFollowedAndWithoutPlanningThereIsNone()
    {
        using var admin = await Factory.AdminAsync();

        var given = await DoneAsync(admin, extra: new { abcScore = "X:1\nT:Mine\nK:G\nGABc|" });
        Assert.Equal("X:1\nT:Mine\nK:G\nGABc|", given.GetProperty("abcScore").GetString());
        Assert.Equal("full", given.GetProperty("chainOfThought").GetString());

        var off = await DoneAsync(admin, extra: new { chainOfThought = "off" });
        Assert.Equal(JsonValueKind.Null, off.GetProperty("abcScore").ValueKind);
        var written = await DoneAsync(admin, extra: new { chainOfThought = "FULL" });
        Assert.Contains("cot=Full", written.GetProperty("abcScore").GetString(), StringComparison.Ordinal);
        Assert.Equal("full", written.GetProperty("chainOfThought").GetString());
    }

    [Fact]
    public async Task CancellingTheTaskStopsTheEngineFreesTheLeaseAndKeepsNothing()
    {
        using var admin = await Factory.AdminAsync();
        // nothing optional given: the defaults apply
        var started = await MusicBrain.StartSongAsync(admin, new { lyrics = "HOLD on", style = "folk" });
        Assert.Equal(30, started.GetProperty("steps").GetInt32());
        Assert.Equal("full", started.GetProperty("chainOfThought").GetString());
        Assert.Equal(JsonValueKind.Null, started.GetProperty("cfg").ValueKind);
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "tokens")));
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync($"/api/tasks/{taskId}/cancel", null)).StatusCode);

        var cancelled = await MusicBrain.WaitSongAsync(admin, id, "Cancelled");
        Assert.NotEqual(JsonValueKind.Null, cancelled.GetProperty("endedAt").ValueKind);
        Assert.Equal(JsonValueKind.Null, cancelled.GetProperty("mediaId").ValueKind);
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));

        // the engine is free for the next request
        await DoneAsync(admin, "quick one");
    }

    [Fact]
    public async Task AnEngineFailureFailsTheSongWithItsError()
    {
        using var admin = await Factory.AdminAsync();

        var started = await StartAsync(admin, "FAIL please");
        var failed = await MusicBrain.WaitSongAsync(admin, started.GetProperty("id").GetGuid(), "Failed");

        Assert.Contains("out of memory", failed.GetProperty("error").GetString(), StringComparison.Ordinal);
        Assert.NotEqual(JsonValueKind.Null, failed.GetProperty("endedAt").ValueKind);
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failed.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Failed", task.GetProperty("state").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task BadRequestsAreRefusedBeforeAnyTaskExists()
    {
        using var admin = await Factory.AdminAsync();

        async Task<HttpStatusCode> Post(object body) => (await admin.PostAsJsonAsync("/api/music/songs", body)).StatusCode;

        var ok = new { lyrics = "la", style = "pop" };
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { style = "pop" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { lyrics = "  ", style = "pop" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { lyrics = "la" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { lyrics = "la", style = "  " }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, steps = 3 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, steps = 101 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, cfg = 0.9 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, cfg = 3.1 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, seed = -1 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, chainOfThought = "weird" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, chainOfThought = "off", abcScore = "X:1" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { lyrics = new string('a', 10_001), ok.style }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, style = new string('a', 2_001) }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { ok.lyrics, ok.style, abcScore = new string('a', 12_001) }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { ok.lyrics, ok.style, model = "nope" }));
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? [new JsonElement()]);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/tasks") ?? [new JsonElement()]);

        // the limits themselves are accepted
        var edge = await MusicBrain.StartSongAsync(admin, new { lyrics = "HOLD " + new string('a', 9_995), style = new string('a', 2_000), steps = 100, cfg = 3, seed = 0 });
        Assert.Equal(0, edge.GetProperty("seed").GetInt64());
        await admin.PostAsync($"/api/tasks/{edge.GetProperty("taskId").GetGuid()}/cancel", null);
        await MusicBrain.WaitSongAsync(admin, edge.GetProperty("id").GetGuid(), "Cancelled");
        var low = await DoneAsync(admin, extra: new { steps = 4, cfg = 1 });
        Assert.Equal(1, low.GetProperty("cfg").GetDouble());
    }

    [Fact]
    public async Task AVariationKeepsTheParametersAndTheScoreWithANewSeed()
    {
        using var admin = await Factory.AdminAsync();
        var parent = await DoneAsync(admin, extra: new { cfg = 1.5, seed = 5 });
        var parentId = parent.GetProperty("id").GetGuid();

        var vary = await MusicBrain.PostAsync(admin, $"/api/music/songs/{parentId}/vary", null, HttpStatusCode.Accepted);

        Assert.Equal(parentId, vary.GetProperty("parentSongId").GetGuid());
        Assert.NotEqual(parentId, vary.GetProperty("id").GetGuid());
        Assert.NotEqual(parent.GetProperty("taskId").GetGuid(), vary.GetProperty("taskId").GetGuid());
        Assert.NotEqual(5, vary.GetProperty("seed").GetInt64());
        Assert.InRange(vary.GetProperty("seed").GetInt64(), 0, long.MaxValue);
        foreach (var field in new[] { "lyrics", "style", "chainOfThought", "steps", "cfg", "abcScore", "modelId" })
        {
            Assert.Equal(parent.GetProperty(field).ToString(), vary.GetProperty(field).ToString());
        }

        var done = await MusicBrain.WaitSongAsync(admin, vary.GetProperty("id").GetGuid());
        Assert.NotEqual(parent.GetProperty("mediaId").GetGuid(), done.GetProperty("mediaId").GetGuid());
        Assert.Equal(vary.GetProperty("seed").GetInt64(), done.GetProperty("seed").GetInt64());

        // a new seed of the caller's, and a new score
        var other = await MusicBrain.PostAsync(admin, $"/api/music/songs/{parentId}/vary", new { seed = 99, keepScore = false }, HttpStatusCode.Accepted);
        Assert.Equal(99, other.GetProperty("seed").GetInt64());
        Assert.Equal(JsonValueKind.Null, other.GetProperty("abcScore").ValueKind);
        var written = await MusicBrain.WaitSongAsync(admin, other.GetProperty("id").GetGuid());
        Assert.Contains("seed=99", written.GetProperty("abcScore").GetString(), StringComparison.Ordinal);

        // the variation of a failed song, and an unknown song
        var failed = await MusicBrain.WaitSongAsync(admin, (await StartAsync(admin, "FAIL")).GetProperty("id").GetGuid(), "Failed");
        await MusicBrain.PostAsync(admin, $"/api/music/songs/{failed.GetProperty("id").GetGuid()}/vary", null, HttpStatusCode.Accepted);
        await MusicBrain.PostAsync(admin, $"/api/music/songs/{Guid.NewGuid()}/vary", null, HttpStatusCode.NotFound);
        Assert.Equal(3, (await admin.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? []).Count(s => s.GetProperty("parentSongId").ValueKind == JsonValueKind.String));
    }

    [Fact]
    public async Task TheScoreAloneIsATaskWhoseResultIsTheAbcText()
    {
        using var admin = await Factory.AdminAsync();

        var started = await MusicBrain.PostAsync(admin, "/api/music/scores", new { style = "lofi piano", chainOfThought = "melody", seed = 3 }, HttpStatusCode.Accepted);
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.Equal("Queued", started.GetProperty("state").GetString());

        JsonElement task = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
            return task.GetProperty("state").GetString() == "Succeeded";
        }));
        Assert.Equal("music", task.GetProperty("module").GetString());
        Assert.Equal("score", task.GetProperty("kind").GetString());
        Assert.Equal("Batch", task.GetProperty("priority").GetString());
        var result = JsonDocument.Parse(task.GetProperty("resultJson").GetString()!).RootElement;
        Assert.Equal(3, result.GetProperty("seed").GetInt64());
        Assert.StartsWith("X:1", result.GetProperty("abcScore").GetString(), StringComparison.Ordinal);
        Assert.Contains("%style=lofi piano", result.GetProperty("abcScore").GetString(), StringComparison.Ordinal);
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        // no song, no audio: only the task
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? [new JsonElement()]);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);

        // the edited score goes into a song
        var song = await DoneAsync(admin, extra: new { abcScore = result.GetProperty("abcScore").GetString() });
        Assert.Equal(result.GetProperty("abcScore").GetString(), song.GetProperty("abcScore").GetString());

        // an engine failure fails the task; refusals come before any task
        var failed = await MusicBrain.PostAsync(admin, "/api/music/scores", new { lyrics = "FAIL", style = "x" }, HttpStatusCode.Accepted);
        JsonElement bad = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            bad = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failed.GetProperty("taskId").GetGuid()}");
            return bad.GetProperty("state").GetString() == "Failed";
        }));
        Assert.Contains("out of memory", bad.GetProperty("error").GetString(), StringComparison.Ordinal);
        await MusicBrain.PostAsync(admin, "/api/music/scores", new { style = "x", chainOfThought = "off" }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, "/api/music/scores", new { lyrics = "la" }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, "/api/music/scores", new { style = "x", seed = -2 }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, "/api/music/scores", new { style = "x", model = "nope" }, HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task SongsAreListedNewestFirstWithFiltersAndPaging()
    {
        using var admin = await Factory.AdminAsync();
        var one = await DoneAsync(admin, "one");
        await Task.Delay(5);
        var two = await DoneAsync(admin, "two");
        await Task.Delay(5);
        await MusicBrain.WaitSongAsync(admin, (await StartAsync(admin, "FAIL")).GetProperty("id").GetGuid(), "Failed");

        async Task<JsonElement[]> List(string query) => await admin.GetFromJsonAsync<JsonElement[]>("/api/music/songs" + query) ?? [];

        Assert.Equal(["FAIL", "two", "one"], (await List("")).Select(s => s.GetProperty("lyrics").GetString()));
        Assert.Equal(["two", "one"], (await List("?state=succeeded")).Select(s => s.GetProperty("lyrics").GetString()));
        Assert.Single(await List("?state=Failed"));
        Assert.Single(await List("?limit=1"));
        Assert.Equal(two.GetProperty("id").GetGuid(), Assert.Single(await List("?limit=1&offset=1")).GetProperty("id").GetGuid());
        Assert.Equal(3, (await List("?limit=100000")).Length);
        Assert.Equal(HttpStatusCode.BadRequest, await StatusOf(admin, "/api/music/songs?state=weird"));
        Assert.Equal(one.GetProperty("id").GetGuid(), (await admin.GetFromJsonAsync<JsonElement>($"/api/music/songs/{one.GetProperty("id").GetGuid()}")).GetProperty("id").GetGuid());
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/music/songs/{Guid.NewGuid()}"));
    }

    [Fact]
    public async Task ASongBecomesANewTrackOfAPlaylistWithItsAudioAsTheTake()
    {
        using var admin = await Factory.AdminAsync();
        var playlist = (await MusicBrain.CreateAsync(admin, "Songs")).GetProperty("id").GetGuid();
        var song = await DoneAsync(admin, extra: new { style = "synthwave" });
        var songId = song.GetProperty("id").GetGuid();
        var mediaId = song.GetProperty("mediaId").GetGuid();
        var url = $"/api/music/playlists/{playlist}/tracks/from-song";

        var tracks = await MusicBrain.PostAsync(admin, url, new { songId });

        var track = Assert.Single(tracks.EnumerateArray());
        Assert.Equal("Neon rain on the avenue", track.GetProperty("title").GetString());
        Assert.Equal("synthwave", track.GetProperty("notes").GetString());
        Assert.Equal(0, track.GetProperty("position").GetInt32());
        Assert.Equal([mediaId], track.GetProperty("takes").EnumerateArray().Select(t => t.GetGuid()));
        Assert.Equal(mediaId, track.GetProperty("retainedTakeMediaId").GetGuid());

        // a title of the caller's, a second track; the same audio may be a take of several tracks
        var more = await MusicBrain.PostAsync(admin, url, new { songId, title = "  My   own title " });
        Assert.Equal(["Neon rain on the avenue", "My own title"], MusicBrain.Titles(more));
        Assert.Equal(2, (await MusicBrain.GetAsync(admin, playlist)).GetProperty("trackCount").GetInt32());

        // the same audio is protected from the library while a playlist holds it
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{mediaId}")).StatusCode);

        // refusals: an unknown song or playlist, a song with no audio yet, a blank body, a title that is too long
        await MusicBrain.PostAsync(admin, url, new { songId = Guid.NewGuid() }, HttpStatusCode.NotFound);
        await MusicBrain.PostAsync(admin, $"/api/music/playlists/{Guid.NewGuid()}/tracks/from-song", new { songId }, HttpStatusCode.NotFound);
        await MusicBrain.PostAsync(admin, url, new { songId, title = new string('t', 201) }, HttpStatusCode.BadRequest);
        var held = await StartAsync(admin, "HOLD on");
        await MusicBrain.PostAsync(admin, url, new { songId = held.GetProperty("id").GetGuid() }, HttpStatusCode.Conflict);
        await admin.PostAsync($"/api/tasks/{held.GetProperty("taskId").GetGuid()}/cancel", null);
        Assert.Equal(2, (await MusicBrain.GetAsync(admin, playlist)).GetProperty("trackCount").GetInt32());

        // a song with only section tags still gets a title
        var tags = await DoneAsync(admin, "[verse]\n[chorus]");
        var untitled = await MusicBrain.PostAsync(admin, url, new { songId = tags.GetProperty("id").GetGuid() });
        Assert.Equal("Song", MusicBrain.Titles(untitled)[^1]);
    }

    [Fact]
    public async Task DeletingASongRemovesItsAudioUnlessAPlaylistUsesItOrAnotherSongHoldsTheSameBytes()
    {
        using var admin = await Factory.AdminAsync();

        // the library refuses to delete the audio of a song; deleting the song removes both
        var song = await DoneAsync(admin);
        var id = song.GetProperty("id").GetGuid();
        var mediaId = song.GetProperty("mediaId").GetGuid();
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/music/songs/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/music/songs/{id}"));
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{mediaId}"));
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/music/songs/{id}")).StatusCode);

        // a playlist that holds the audio keeps the song too, until the track goes
        var playlist = (await MusicBrain.CreateAsync(admin)).GetProperty("id").GetGuid();
        var kept = await DoneAsync(admin, extra: new { seed = 11 });
        var keptId = kept.GetProperty("id").GetGuid();
        var tracks = await MusicBrain.PostAsync(admin, $"/api/music/playlists/{playlist}/tracks/from-song", new { songId = keptId });
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/music/songs/{keptId}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/music/songs/{keptId}"));
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{kept.GetProperty("mediaId").GetGuid()}"));
        Assert.Equal(HttpStatusCode.OK, (await admin.DeleteAsync($"/api/music/playlists/{playlist}/tracks/{tracks[0].GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/music/songs/{keptId}")).StatusCode);

        // two songs with the same bytes share the library file
        var a = await DoneAsync(admin, extra: new { seed = 3 });
        var b = await DoneAsync(admin, extra: new { seed = 3 });
        var shared = a.GetProperty("mediaId").GetGuid();
        Assert.Equal(shared, b.GetProperty("mediaId").GetGuid());
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/music/songs/{a.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{shared}"));
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/music/songs/{b.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{shared}"));
    }

    [Fact]
    public async Task DeletingARunningSongCancelsItAndFreesTheEngine()
    {
        using var admin = await Factory.AdminAsync();
        var started = await StartAsync(admin, "HOLD on");
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "tokens")));

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/music/songs/{id}")).StatusCode);

        Assert.Equal("Cancelled", (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString());
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/music/songs/{id}"));
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersSongs()
    {
        using var admin = await Factory.AdminAsync();
        await Factory.CreateAccountAsync(admin, "bob");
        using var bob = await Factory.LoginAsync("bob");
        var song = await DoneAsync(admin);
        var id = song.GetProperty("id").GetGuid();
        var mediaId = song.GetProperty("mediaId").GetGuid();
        var bobsPlaylist = (await MusicBrain.CreateAsync(bob)).GetProperty("id").GetGuid();

        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? [new JsonElement()]);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(bob, $"/api/music/songs/{id}"));
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/music/songs/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsync($"/api/music/songs/{id}/vary", null)).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync($"/api/music/playlists/{bobsPlaylist}/tracks/from-song", new { songId = id })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(bob, $"/api/media/{mediaId}"));
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/music/songs/{id}"));

        // the same song in two accounts: two songs, two library rows
        var bobs = await DoneAsync(bob);
        Assert.Single(await bob.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? []);
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/songs") ?? []);
        Assert.NotEqual(mediaId, bobs.GetProperty("mediaId").GetGuid());
    }

    [Fact]
    public async Task OnlyAKeyWithTheMusicScopeReachesTheSongs()
    {
        using var admin = await Factory.AdminAsync();
        using var music = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "music"));
        using var video = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "video"));
        using var llm = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "llm", "mcp"));
        using var anonymous = Factory.NewClient();

        foreach (var url in new[] { "/api/music/songs", "/api/music/models" })
        {
            Assert.Equal(HttpStatusCode.OK, await StatusOf(music, url));
            Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(video, url));
            Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(llm, url));
            Assert.Equal(HttpStatusCode.Unauthorized, await StatusOf(anonymous, url));
        }

        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/api/music/songs", new { lyrics = "la", style = "pop" })).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await video.PostAsJsonAsync("/api/music/scores", new { style = "pop" })).StatusCode);
        // the key works end to end, and reads the audio it made
        var done = await MusicBrain.WaitSongAsync(music, (await StartAsync(music)).GetProperty("id").GetGuid());
        Assert.Equal(HttpStatusCode.OK, await StatusOf(music, $"/api/media/{done.GetProperty("mediaId").GetGuid()}"));
        // and a regular console user has the scope
        await Factory.CreateAccountAsync(admin, "bob");
        using var bob = await Factory.LoginAsync("bob");
        Assert.Equal(HttpStatusCode.OK, await StatusOf(bob, "/api/music/songs"));
    }

    [Fact]
    public async Task ModelsComeFromTheManifestsAndFromTheRunningEngine()
    {
        using var admin = await Factory.AdminAsync();

        var model = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/models") ?? []);
        Assert.Equal("fake-music", model.GetProperty("id").GetString());
        Assert.Equal("fake-music", model.GetProperty("engineId").GetString());
        Assert.NotEqual(JsonValueKind.Undefined, model.GetProperty("state").ValueKind);
        Assert.NotEqual(JsonValueKind.Undefined, model.GetProperty("licenseAccepted").ValueKind);
        Assert.Equal(JsonValueKind.Null, model.GetProperty("languages").ValueKind);
        Assert.Equal(JsonValueKind.Null, model.GetProperty("maxSeconds").ValueKind);

        await DoneAsync(admin);
        await _brain.WaitUntilLeasesAreFreeAsync();

        var after = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/models") ?? []);
        Assert.Equal(["en", "zh"], after.GetProperty("languages").EnumerateArray().Select(l => l.GetString()));
        Assert.Equal(240, after.GetProperty("maxSeconds").GetInt32());
    }

    [Fact]
    public async Task ASecondModelWithTheSameFilePathIsAPartOfTheSongModel()
    {
        using var admin = await Factory.AdminAsync();
        var store = Factory.Services.GetRequiredService<ServeurIa.Core.Models.IModelStore>();
        var local = Path.Combine(_brain.Dir, "weights", "model.safetensors");
        Directory.CreateDirectory(Path.GetDirectoryName(local)!);
        await File.WriteAllBytesAsync(local, MusicBrain.Weights);

        async Task<JsonElement> Model() => Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/music/models") ?? []);

        async Task ImportAsync(string modelId)
        {
            var response = await admin.PostAsJsonAsync("/api/models/import", new { engineId = "fake-music", modelId, fileMap = new Dictionary<string, string> { ["model.safetensors"] = local } });
            var taskId = (await BrainFactory.Json(response)).GetProperty("taskId").GetGuid();
            Assert.True(await BrainFactory.WaitUntil(async () => (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString() == "Succeeded"));
        }

        // one model to name, not two; it is only as licensed and as ready as both of its parts together
        Assert.Equal("fake-music", (await Model()).GetProperty("id").GetString());
        Assert.False((await Model()).GetProperty("licenseAccepted").GetBoolean());
        await admin.PostAsync("/api/models/fake-music/fake-music/accept-license", null);
        Assert.False((await Model()).GetProperty("licenseAccepted").GetBoolean());
        await admin.PostAsync("/api/models/fake-music/fake-music-vae/accept-license", null);
        Assert.True((await Model()).GetProperty("licenseAccepted").GetBoolean());

        await ImportAsync("fake-music");
        Assert.Equal("Pending", (await Model()).GetProperty("state").GetString());
        await ImportAsync("fake-music-vae");
        Assert.Equal("Ready", (await Model()).GetProperty("state").GetString());

        // each model gets its own models file, with the same key, and neither breaks the other
        var main = JsonDocument.Parse(await File.ReadAllTextAsync((await store.WriteModelsJsonAsync("fake-music", "fake-music", default))!)).RootElement;
        var vae = JsonDocument.Parse(await File.ReadAllTextAsync((await store.WriteModelsJsonAsync("fake-music", "fake-music-vae", default))!)).RootElement;
        Assert.Equal(local, main.GetProperty("model.safetensors").GetString());
        Assert.Equal(local, vae.GetProperty("model.safetensors").GetString());

        // a song is routed to the engine for the song model, whose manifest holds both
        var done = await DoneAsync(admin, extra: new { model = "fake-music" });
        Assert.Equal("fake-music", done.GetProperty("modelId").GetString());
        await MusicBrain.PostAsync(admin, "/api/music/songs", new { lyrics = "la", style = "x", model = "fake-music-vae" }, HttpStatusCode.NotFound);
    }

    [Fact]
    public async Task TheEngineRemarksOnTheLyricsComeBackAsWarnings()
    {
        using var admin = await Factory.AdminAsync();

        var plain = await DoneAsync(admin, "no section tag here");
        var tagged = await DoneAsync(admin, "[verse] sung words");

        Assert.Equal(["No section tag in the lyrics."], plain.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()));
        Assert.Empty(tagged.GetProperty("warnings").EnumerateArray());
    }

    [Fact]
    public async Task ASongLeftRunningByARestartIsFailed()
    {
        using var admin = await Factory.AdminAsync();
        var started = await StartAsync(admin, "HOLD on");
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "tokens")));

        // what the module does at the next start; the core fails the unfinished tasks the same way
        var hosted = Factory.Services.GetServices<IHostedService>().Single(s => s.GetType().FullName!.Contains("MusicModule", StringComparison.Ordinal));
        await hosted.StartAsync(default);

        var failed = await admin.GetFromJsonAsync<JsonElement>($"/api/music/songs/{id}");
        Assert.Equal("Failed", failed.GetProperty("state").GetString());
        Assert.Equal("interrupted by restart", failed.GetProperty("error").GetString());
        await admin.PostAsync($"/api/tasks/{taskId}/cancel", null);
    }
}
