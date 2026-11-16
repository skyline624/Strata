using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Video;

/// <summary>
/// Generation through the real scheduler and the real FakeEngine process, the library, LoRAs, scopes and account isolation.
/// Montages and contact sheets, which need ffmpeg, are in <see cref="VideoMontageTests"/>.
/// </summary>
public sealed class VideoApiTests : IDisposable
{
    private readonly VideoBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private BrainFactory Factory => _brain.Factory;

    /// <summary>What the fake engine received, read back from the produced file.</summary>
    private static async Task<JsonElement> EchoAsync(HttpClient client, Guid mediaId)
    {
        var bytes = await client.GetByteArrayAsync($"/api/media/{mediaId}");
        var text = Encoding.UTF8.GetString(bytes);
        return JsonDocument.Parse(text[text.IndexOf("free{", StringComparison.Ordinal)..][4..]).RootElement.Clone();
    }

    private static async Task<string> TempFileAsync(string name, byte[] content)
    {
        var path = Path.Combine(Directory.CreateTempSubdirectory("sia-video-").FullName, name);
        await File.WriteAllBytesAsync(path, content);
        return path;
    }

    private static async Task<bool> StageIs(HttpClient client, Guid taskId, string stage) =>
        (await client.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("stage").GetString()?.StartsWith(stage, StringComparison.Ordinal) == true;

    [Fact]
    public async Task ASequenceIsGeneratedThroughTheSchedulerAndStoredInTheLibrary()
    {
        using var admin = await Factory.AdminAsync();

        var started = await VideoBrain.StartAsync(admin, new { model = "fake-video", prompt = "a cat on a roof", seed = 7, width = 96, height = 64 });
        Assert.Equal("Queued", started.GetProperty("state").GetString());
        Assert.Equal("fake-video", started.GetProperty("engineId").GetString());
        Assert.Equal("text", started.GetProperty("mode").GetString());
        var id = started.GetProperty("id").GetGuid();
        var done = await VideoBrain.WaitAsync(admin, id);

        Assert.Equal(7, done.GetProperty("seed").GetInt64());
        Assert.Equal("a cat on a roof", done.GetProperty("params").GetProperty("prompt").GetString());
        var mediaId = done.GetProperty("mediaId").GetGuid();
        var media = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{mediaId}/info");
        Assert.Equal("video", media.GetProperty("kind").GetString());
        Assert.Equal("video/mp4", media.GetProperty("mimeType").GetString());
        // content-addressed under {DataDir}/media/library/<sha[0..2]>/<sha>.mp4
        var sha = media.GetProperty("sha256").GetString()!;
        Assert.Equal(64, sha.Length);
        Assert.True(File.Exists(Path.Combine(Factory.DataDir, "media", "library", sha[..2], sha + ".mp4")));

        var echo = await EchoAsync(admin, mediaId);
        Assert.Equal("a cat on a roof", echo.GetProperty("prompt").GetString());
        Assert.Equal("Text", echo.GetProperty("mode").GetString());
        Assert.Equal(7UL, echo.GetProperty("seed").GetUInt64());

        // the task carries the progress, ends first, and the lease is back
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{done.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("video", task.GetProperty("module").GetString());
        Assert.Equal("Batch", task.GetProperty("priority").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        Assert.Contains(mediaId.ToString(), task.GetProperty("resultJson").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.EngineId == "fake-video" && i.ProcessId > 0);
        Assert.Empty(Directory.GetFiles(Path.Combine(Factory.DataDir, "media", "library", "tmp")));
    }

    [Fact]
    public async Task ProgressIsMappedOntoTheTaskBar()
    {
        using var admin = await Factory.AdminAsync();
        var started = await VideoBrain.StartAsync(admin, new { prompt = "slow", steps = 1000 });
        var taskId = started.GetProperty("taskId").GetGuid();

        var seen = new List<(long Done, string? Stage)>();
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
            seen.Add((task.GetProperty("progressDone").GetInt64(), task.GetProperty("stage").GetString()));
            return seen.Any(s => s.Stage?.StartsWith("denoise", StringComparison.Ordinal) == true && s.Done > 8);
        }));
        Assert.All(seen, s => Assert.InRange(s.Done, 0, 99));
        // the stage keys the console reads: encode, "denoise n/N", decode, mux
        Assert.Matches(@"^denoise \d+/1000$", seen.Last(s => s.Stage?.StartsWith("denoise", StringComparison.Ordinal) == true).Stage!);
        await admin.PostAsync($"/api/tasks/{taskId}/cancel", null);
        await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), "Cancelled");
    }

    [Fact]
    public async Task CancellingTheTaskStopsTheEngineAndFreesTheLease()
    {
        using var admin = await Factory.AdminAsync();
        var started = await VideoBrain.StartAsync(admin, new { model = "fake-video", prompt = "long one", steps = 1000 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "denoise")));
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync($"/api/tasks/{taskId}/cancel", null)).StatusCode);

        var cancelled = await VideoBrain.WaitAsync(admin, id, "Cancelled");
        Assert.NotEqual(JsonValueKind.Null, cancelled.GetProperty("endedAt").ValueKind);
        Assert.Equal(JsonValueKind.Null, cancelled.GetProperty("mediaId").ValueKind);
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);

        // the engine is free for the next request
        var next = await VideoBrain.StartAsync(admin, new { prompt = "quick one" });
        await VideoBrain.WaitAsync(admin, next.GetProperty("id").GetGuid());
    }

    [Fact]
    public async Task AnEngineFailureFailsTheSequenceWithItsError()
    {
        using var admin = await Factory.AdminAsync();

        var started = await VideoBrain.StartAsync(admin, new { prompt = "FAIL please" });
        var failed = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), "Failed");

        Assert.Contains("out of memory", failed.GetProperty("error").GetString());
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failed.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Failed", task.GetProperty("state").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
    }

    [Fact]
    public async Task AContinuationFeedsTheParentVideoToTheEngine()
    {
        using var admin = await Factory.AdminAsync();
        var first = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "the car stops" })).GetProperty("id").GetGuid());
        var parentMedia = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{first.GetProperty("mediaId").GetGuid()}/info");

        var response = await admin.PostAsJsonAsync($"/api/video/sequences/{first.GetProperty("id").GetGuid()}/continue", new { prompt = "the door opens" });
        var started = await VideoBrain.Json(response, HttpStatusCode.Accepted);
        var second = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid());

        Assert.Equal("continuation", second.GetProperty("mode").GetString());
        Assert.Equal(first.GetProperty("id").GetGuid(), second.GetProperty("parentSequenceId").GetGuid());
        Assert.Equal("fake-video", second.GetProperty("modelId").GetString());
        var echo = await EchoAsync(admin, second.GetProperty("mediaId").GetGuid());
        Assert.Equal("Continuation", echo.GetProperty("mode").GetString());
        Assert.Equal("the door opens", echo.GetProperty("prompt").GetString());
        Assert.Contains(parentMedia.GetProperty("sha256").GetString()!, echo.GetProperty("continue_from_path").GetString());
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>($"/api/video/sequences?parent={first.GetProperty("id").GetGuid()}") ?? []);

        // a sequence that has no video cannot be continued
        var failed = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "FAIL" })).GetProperty("id").GetGuid(), "Failed");
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsJsonAsync($"/api/video/sequences/{failed.GetProperty("id").GetGuid()}/continue", new { prompt = "x" })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsJsonAsync($"/api/video/sequences/{Guid.NewGuid()}/continue", new { prompt = "x" })).StatusCode);
    }

    [Fact]
    public async Task BadRequestsAreRefusedBeforeAnyTaskExists()
    {
        using var admin = await Factory.AdminAsync();

        async Task<HttpStatusCode> Post(object body) => (await admin.PostAsJsonAsync("/api/video/sequences", body)).StatusCode;

        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = " " }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { model = "nope", prompt = "x" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", mode = "frames" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", mode = "references" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", mode = "continuation" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", mode = "dance" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", width = 100000 }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { prompt = "x", firstFrameMediaId = Guid.NewGuid() }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { prompt = "x", loras = new[] { new { loraId = Guid.NewGuid(), weight = 1 } } }));
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/sequences") ?? [new JsonElement()]);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/tasks") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task ReferencesFramesAudioAndLorasReachTheEngineAsFilePaths()
    {
        using var admin = await Factory.AdminAsync();
        var video = await VideoBrain.ImportAsync(admin, VideoBrain.Fixture);
        var picture = await TempFileAsync("first.png", Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="));
        var image = await VideoBrain.ImportAsync(admin, picture);
        var lora = await TempFileAsync("zq7.safetensors", new byte[64]);
        var imported = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/loras/import", new { name = "zq7", baseModel = "fake-video", path = lora }), HttpStatusCode.Created);

        var started = await VideoBrain.StartAsync(admin, new
        {
            prompt = "refs",
            references = new[] { new { mediaId = video, role = "structure" }, new { mediaId = image, role = "style" } },
            firstFrameMediaId = image,
            audioMediaId = video,
            loras = new[] { new { loraId = imported.GetProperty("lora").GetProperty("id").GetGuid(), weight = 0.8 } },
        });
        Assert.Equal("references", started.GetProperty("mode").GetString());
        var done = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid());

        var echo = await EchoAsync(admin, done.GetProperty("mediaId").GetGuid());
        var references = echo.GetProperty("references").EnumerateArray().ToList();
        Assert.Equal(["structure", "style"], references.Select(r => r.GetProperty("Role").GetString()));
        Assert.All(references, r => Assert.True(File.Exists(r.GetProperty("Path").GetString())));
        Assert.True(File.Exists(echo.GetProperty("first_frame_path").GetString()));
        Assert.True(File.Exists(echo.GetProperty("audio_path").GetString()));
        var sent = Assert.Single(echo.GetProperty("loras").EnumerateArray());
        Assert.Equal(lora, sent.GetProperty("Path").GetString());
        Assert.Equal(0.8, sent.GetProperty("Weight").GetDouble(), 3);

        // a wrong kind of media is refused
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/video/sequences", new { prompt = "x", audioMediaId = image })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/video/sequences", new { prompt = "x", firstFrameMediaId = video })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/video/sequences", new { prompt = "x", references = new[] { new { mediaId = video, role = "boss" } } })).StatusCode);
    }

    [Fact]
    public async Task SequencesAreListedWithFiltersAndDeleted()
    {
        using var admin = await Factory.AdminAsync();
        var ok = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "one" })).GetProperty("id").GetGuid());
        await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "FAIL" })).GetProperty("id").GetGuid(), "Failed");

        async Task<JsonElement[]> List(string query) => await admin.GetFromJsonAsync<JsonElement[]>("/api/video/sequences" + query) ?? [];

        Assert.Equal(2, (await List("")).Length);
        Assert.Equal("one", Assert.Single(await List("?state=succeeded")).GetProperty("params").GetProperty("prompt").GetString());
        Assert.Single(await List("?state=Failed"));
        Assert.Equal(2, (await List("?model=fake-video&mode=text")).Length);
        Assert.Empty(await List("?mode=frames"));
        Assert.Single(await List("?limit=1"));
        Assert.Single(await List("?limit=1&offset=1"));
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.GetAsync("/api/video/sequences?state=weird")).StatusCode);

        // the video is still used by its sequence; deleting the sequence frees it
        var mediaId = ok.GetProperty("mediaId").GetGuid();
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/video/sequences/{ok.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/video/sequences/{ok.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/media/{mediaId}")).StatusCode);
    }

    [Fact]
    public async Task DeletingARunningSequenceCancelsIt()
    {
        using var admin = await Factory.AdminAsync();
        var started = await VideoBrain.StartAsync(admin, new { prompt = "long", steps = 1000 });
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "denoise")));

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/video/sequences/{started.GetProperty("id").GetGuid()}")).StatusCode);

        Assert.Equal("Cancelled", (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
    }

    [Fact]
    public async Task TheLibraryDeduplicatesStreamsWithRangesAndRefusesWhatIsNotMedia()
    {
        using var admin = await Factory.AdminAsync();

        var created = await VideoBrain.UploadAsync(admin, VideoBrain.Fixture, "my clip.MP4");
        Assert.Equal(HttpStatusCode.Created, created.StatusCode);
        var media = await VideoBrain.Json(created);
        var id = media.GetProperty("id").GetGuid();
        Assert.Equal("my clip.MP4", media.GetProperty("originalName").GetString());
        Assert.Equal($"/api/media/{id}", media.GetProperty("url").GetString());
        Assert.Equal(new FileInfo(VideoBrain.Fixture).Length, media.GetProperty("bytes").GetInt64());

        // the same bytes again: the same row
        var again = await VideoBrain.UploadAsync(admin, VideoBrain.Fixture, "other name.mp4");
        Assert.Equal(HttpStatusCode.OK, again.StatusCode);
        Assert.Equal(id, (await VideoBrain.Json(again)).GetProperty("id").GetGuid());
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? []);

        // Range
        var whole = await admin.GetByteArrayAsync($"/api/media/{id}");
        using var request = new HttpRequestMessage(HttpMethod.Get, $"/api/media/{id}") { Headers = { Range = new RangeHeaderValue(4, 13) } };
        var part = await admin.SendAsync(request);
        Assert.Equal(HttpStatusCode.PartialContent, part.StatusCode);
        Assert.Equal("video/mp4", part.Content.Headers.ContentType?.MediaType);
        Assert.Equal(new ContentRangeHeaderValue(4, 13, whole.Length), part.Content.Headers.ContentRange);
        Assert.Equal(whole[4..14], await part.Content.ReadAsByteArrayAsync());
        using var tail = new HttpRequestMessage(HttpMethod.Get, $"/api/media/{id}") { Headers = { Range = new RangeHeaderValue(whole.Length - 5, null) } };
        Assert.Equal(whole[^5..], await (await admin.SendAsync(tail)).Content.ReadAsByteArrayAsync());
        Assert.Contains("bytes", (await admin.GetAsync($"/api/media/{id}")).Headers.AcceptRanges);

        // filters
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/media?kind=video&q=clip") ?? []);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media?kind=image") ?? [new JsonElement()]);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.GetAsync("/api/media?kind=pdf")).StatusCode);

        // refusals
        var text = await TempFileAsync("notes.txt", "hello"u8.ToArray());
        Assert.Equal(HttpStatusCode.UnsupportedMediaType, (await VideoBrain.UploadAsync(admin, text)).StatusCode);
        using var none = new MultipartFormDataContent { { new StringContent("x"), "other" } };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync("/api/media", none)).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync("/api/media", JsonContent.Create(new { }))).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/media/{Guid.NewGuid()}")).StatusCode);

        // an unused file can be deleted
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{id}")).StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
    }

    [FfmpegFact]
    public async Task ThumbnailsAreMadeAndTextMasqueradingAsVideoIsRefused()
    {
        using var admin = await Factory.AdminAsync();
        var id = await VideoBrain.ImportAsync(admin, VideoBrain.Fixture);

        var info = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{id}/info");
        Assert.Equal(96, info.GetProperty("width").GetInt32());
        Assert.Equal(64, info.GetProperty("height").GetInt32());
        Assert.Equal(1.0, info.GetProperty("durationSeconds").GetDouble(), 1);
        var thumbnail = await admin.GetAsync($"/api/media/{id}/thumbnail");
        Assert.Equal("image/jpeg", thumbnail.Content.Headers.ContentType?.MediaType);
        Assert.Equal([0xFF, 0xD8], (await thumbnail.Content.ReadAsByteArrayAsync())[..2]);

        var fake = await TempFileAsync("fake.mp4", "not a video at all"u8.ToArray());
        Assert.Equal(HttpStatusCode.UnsupportedMediaType, (await VideoBrain.UploadAsync(admin, fake)).StatusCode);
        // audio has no picture
        var tone = Path.Combine(Path.GetDirectoryName(fake)!, "tone.wav");
        await VideoBrain.MakeToneAsync(tone, 1);
        var audio = await VideoBrain.Json(await VideoBrain.UploadAsync(admin, tone));
        Assert.Equal("audio", audio.GetProperty("kind").GetString());
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/media/{audio.GetProperty("id").GetGuid()}/thumbnail")).StatusCode);
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersWork()
    {
        using var admin = await Factory.AdminAsync();
        using var bob = await _brain.UserAsync(admin, "bob");
        var sequence = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "private" })).GetProperty("id").GetGuid());
        var sequenceId = sequence.GetProperty("id").GetGuid();
        var mediaId = sequence.GetProperty("mediaId").GetGuid();
        var lora = await TempFileAsync("mine.safetensors", new byte[8]);
        var loraId = (await VideoBrain.Json(await admin.PostAsJsonAsync("/api/loras/import", new { path = lora }))).GetProperty("lora").GetProperty("id").GetGuid();

        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/video/sequences") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/loras") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/tasks") ?? [new JsonElement()]);
        foreach (var url in new[] { $"sequences/{sequenceId}", $"media/{mediaId}", $"media/{mediaId}/info", $"media/{mediaId}/thumbnail", $"media/{mediaId}/sheet" })
        {
            Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/video/{url}")).StatusCode);
        }

        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/video/sequences/{sequenceId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/loras/{loraId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync($"/api/video/sequences/{sequenceId}/continue", new { prompt = "x" })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync("/api/video/sequences", new { prompt = "x", firstFrameMediaId = mediaId })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync("/api/video/sequences", new { prompt = "x", loras = new[] { new { loraId, weight = 1 } } })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync("/api/video/montages", new { items = new[] { new { mediaId } } })).StatusCode);
        // nor can a task be cancelled across accounts
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsync($"/api/tasks/{sequence.GetProperty("taskId").GetGuid()}/cancel", null)).StatusCode);

        // the same bytes in two accounts: two rows, one file, and one account's delete leaves the other's readable
        var bobMedia = await VideoBrain.ImportAsync(bob, VideoBrain.Fixture);
        var adminMedia = await VideoBrain.ImportAsync(admin, VideoBrain.Fixture);
        Assert.NotEqual(bobMedia, adminMedia);
        Assert.Equal(HttpStatusCode.NoContent, (await bob.DeleteAsync($"/api/media/{bobMedia}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/media/{adminMedia}")).StatusCode);
    }

    [Fact]
    public async Task LorasAreImportedByAnAdminUploadedByAnyoneAndDeleted()
    {
        using var admin = await Factory.AdminAsync();
        using var bob = await _brain.UserAsync(admin, "bob");
        var content = new byte[4096];
        Random.Shared.NextBytes(content);
        var path = await TempFileAsync("zq7vex-h3-1000.safetensors", content);
        var folder = Path.GetDirectoryName(path)!;
        var expectedSha = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(content));

        // a path on the server is for the administrator
        Assert.Equal(HttpStatusCode.Forbidden, (await bob.PostAsJsonAsync("/api/loras/import", new { path })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/loras/import", new { path = "relative/x.safetensors" })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/loras/import", new { path = Path.Combine(folder, "x.bin") })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsJsonAsync("/api/loras/import", new { path = Path.Combine(folder, "missing.safetensors") })).StatusCode);

        var imported = await VideoBrain.Json(
            await admin.PostAsJsonAsync("/api/loras/import", new { name = "Zq7", baseModel = "minimax-h3", path, card = new { trigger = "zq7vex" } }),
            HttpStatusCode.Created);
        var lora = imported.GetProperty("lora");
        Assert.Equal("imported", lora.GetProperty("source").GetString());
        Assert.Equal(4096, lora.GetProperty("bytes").GetInt64());
        Assert.Equal("zq7vex", lora.GetProperty("card").GetProperty("trigger").GetString());
        Assert.Equal("minimax-h3", lora.GetProperty("baseModel").GetString());
        // the hash is computed in the background, by a task
        var taskId = imported.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(async () => (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString() == "Succeeded"));
        var listed = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/loras") ?? []);
        Assert.Equal(expectedSha, listed.GetProperty("sha256").GetString());
        // names are unique per account, whatever the case
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsJsonAsync("/api/loras/import", new { name = "zq7", path })).StatusCode);

        // deleting an imported LoRA leaves the file where it is
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/loras/{lora.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.True(File.Exists(path));

        // anyone can upload one; deleting it deletes the file
        using var form = new MultipartFormDataContent
        {
            { new ByteArrayContent(content), "file", "mine.safetensors" },
            { new StringContent("Mine"), "name" },
            { new StringContent("{\"trigger\":\"x\"}"), "card" },
        };
        var uploaded = await VideoBrain.Json(await bob.PostAsync("/api/loras", form), HttpStatusCode.Created);
        Assert.Equal("uploaded", uploaded.GetProperty("source").GetString());
        Assert.Equal(expectedSha, uploaded.GetProperty("sha256").GetString());
        var uploadDir = Path.Combine(Factory.DataDir, "media", "loras");
        Assert.Single(Directory.GetFiles(uploadDir, "*.safetensors", SearchOption.AllDirectories));
        Assert.Equal(HttpStatusCode.NoContent, (await bob.DeleteAsync($"/api/loras/{uploaded.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Empty(Directory.GetFiles(uploadDir, "*.safetensors", SearchOption.AllDirectories));

        using var wrong = new MultipartFormDataContent { { new ByteArrayContent(content), "file", "mine.bin" } };
        Assert.Equal(HttpStatusCode.BadRequest, (await bob.PostAsync("/api/loras", wrong)).StatusCode);
    }

    [Fact]
    public async Task ModelsComeFromTheManifestsAndFromTheRunningEngine()
    {
        using var admin = await Factory.AdminAsync();

        var model = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/models") ?? []);
        Assert.Equal("fake-video", model.GetProperty("id").GetString());
        Assert.Equal("fake-video", model.GetProperty("engineId").GetString());
        Assert.Equal(JsonValueKind.Null, model.GetProperty("frameGrid").ValueKind);

        await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "warm up" })).GetProperty("id").GetGuid());
        await _brain.WaitUntilLeasesAreFreeAsync();

        var after = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/models") ?? []);
        Assert.Equal("8n+1", after.GetProperty("frameGrid").GetString());
        Assert.Equal(24, after.GetProperty("defaultFps").GetInt32());
        Assert.True(after.GetProperty("loras").GetBoolean());
        Assert.Equal(["text", "frames", "references", "continuation"], after.GetProperty("modes").EnumerateArray().Select(m => m.GetString()));
    }

    [Fact]
    public async Task OnlyAKeyWithTheVideoScopeReachesTheApi()
    {
        using var admin = await Factory.AdminAsync();
        using var studio = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "video"));
        using var llm = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "llm", "audio", "mcp"));
        using var anonymous = Factory.CreateClient();

        foreach (var url in new[] { "/api/video/sequences", "/api/media", "/api/loras", "/api/video/montages", "/api/video/models" })
        {
            Assert.Equal(HttpStatusCode.OK, (await studio.GetAsync(url)).StatusCode);
            Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync(url)).StatusCode);
            Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync(url)).StatusCode);
        }

        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/api/video/sequences", new { prompt = "x" })).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/api/video/prompt/ref2va", new { })).StatusCode);
        // the key works end to end
        var started = await VideoBrain.StartAsync(studio, new { prompt = "from a key" });
        await VideoBrain.WaitAsync(studio, started.GetProperty("id").GetGuid());
    }

    [Fact]
    public async Task ARegularConsoleUserHasTheVideoScope()
    {
        using var admin = await Factory.AdminAsync();
        using var bob = await _brain.UserAsync(admin, "bob");

        var started = await VideoBrain.StartAsync(bob, new { prompt = "bob's clip" });
        var done = await VideoBrain.WaitAsync(bob, started.GetProperty("id").GetGuid());

        Assert.Equal(HttpStatusCode.OK, (await bob.GetAsync($"/api/media/{done.GetProperty("mediaId").GetGuid()}")).StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/sequences") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task TheRef2VaHelperComposesAPromptAndExplainsWhatIsMissing()
    {
        using var admin = await Factory.AdminAsync();

        var ok = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/video/prompt/ref2va", new { framing = "A static shot", style = "a cartoon", summary = "a cat sits" }));
        Assert.StartsWith("subject_definitions:\n\n\nsummary:\n[reference generation] a cat sits.", ok.GetProperty("prompt").GetString());
        Assert.Empty(ok.GetProperty("labels").GetProperty("references").EnumerateArray());

        var refused = await admin.PostAsJsonAsync("/api/video/prompt/ref2va", new { framing = "", style = "x", summary = "y" });
        var problem = await VideoBrain.Json(refused, HttpStatusCode.UnprocessableEntity);
        Assert.Equal("field_required", problem.GetProperty("code").GetString());
        Assert.Equal(["framing"], problem.GetProperty("details").GetProperty("fields").EnumerateArray().Select(f => f.GetString()));
    }

    [Fact]
    public async Task ASequenceLeftRunningByARestartIsFailed()
    {
        using var admin = await Factory.AdminAsync();
        var started = await VideoBrain.StartAsync(admin, new { prompt = "long", steps = 1000 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageIs(admin, taskId, "denoise")));

        // what the module does at the next start; the core fails the unfinished tasks the same way
        var hosted = Factory.Services.GetServices<IHostedService>().Single(s => s.GetType().FullName!.Contains("VideoModule", StringComparison.Ordinal));
        await hosted.StartAsync(default);

        Assert.Equal("Failed", (await admin.GetFromJsonAsync<JsonElement>($"/api/video/sequences/{id}")).GetProperty("state").GetString());
        await admin.PostAsync($"/api/tasks/{taskId}/cancel", null);
    }
}
