using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Llm;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Music;

/// <summary>
/// The drafting of titles, scene and description through the real LLM module and the FakeEngine. The fake answers with the
/// <c>&lt;reply&gt;...&lt;/reply&gt;</c> found in the last user message, which the tests put in the notes of the tracks (the prompts quote them).
/// </summary>
public sealed class MusicDraftingTests : IDisposable
{
    private const string Everything = """<reply>{"titles": ["Chrome Dawn", "Original Song", "Night Pulse", "chrome dawn", "Original Mix 1986", "Glass Rain"], "image": "A neon road at dusk", "motion": "Neon pulses slowly", "hook": ["Para one.", "Para two."], "perfectFor": "Perfect for: night drives, focus."}</reply>""";

    private readonly ConcurrentQueue<Call> _calls = new();
    private readonly MusicBrain _brain;

    public MusicDraftingTests()
    {
        _brain = new MusicBrain(s =>
        {
            // Spy on the ILlmClient the LLM module registered: what the drafting asks for and how.
            var registered = s.Last(d => d.ServiceType == typeof(ILlmClient));
            s.AddScoped<ILlmClient>(sp => new SpyLlmClient((ILlmClient)ActivatorUtilities.CreateInstance(sp, registered.ImplementationType!), _calls));
        });
    }

    public void Dispose() => _brain.Dispose();

    private sealed record Call(Guid Account, string? Model, IReadOnlyList<(string role, string text)> Messages, int? MaxTokens, LlmOptions? Options);

    private sealed class SpyLlmClient(ILlmClient inner, ConcurrentQueue<Call> calls) : ILlmClient
    {
        public IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default)
        {
            calls.Enqueue(new Call(Guid.Empty, model, messages, maxTokens, options));
            return inner.CompleteAsync(model, messages, maxTokens, options, ct);
        }

        public IAsyncEnumerable<string> CompleteAsync(Guid accountId, string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default)
        {
            calls.Enqueue(new Call(accountId, model, messages, maxTokens, options));
            return inner.CompleteAsync(accountId, model, messages, maxTokens, options, ct);
        }

        public Task<LlmReply> ChatAsync(Guid accountId, string? model, IReadOnlyList<LlmMessage> messages, IReadOnlyList<LlmTool> tools, string? toolChoice = null, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default) =>
            inner.ChatAsync(accountId, model, messages, tools, toolChoice, maxTokens, options, ct);
    }

    private static string Url(Guid playlist, string path = "") => $"/api/music/playlists/{playlist}{path}";

    /// <summary>A playlist of two tracks, both with <paramref name="notes"/>, from a source whose title is "Original Mix 1986".</summary>
    private static async Task<(Guid Id, Guid[] Tracks)> PlaylistAsync(HttpClient admin, string notes)
    {
        var playlist = await MusicBrain.CreateAsync(admin, "Drafts", new { source = "https://youtu.be/xyz\nOriginal Mix 1986\nIts description" });
        var id = playlist.GetProperty("id").GetGuid();
        await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = "Original Song", originalTitle = "Original Song", notes });
        var tracks = await MusicBrain.PostAsync(admin, Url(id, "/tracks"), new { title = "Other Song", originalTitle = "Other Song", notes });
        return (id, [.. tracks.EnumerateArray().Select(t => t.GetProperty("id").GetGuid())]);
    }

    [Fact]
    public async Task AllTheTextsAreDraftedFromTheLocalModelAndTheTitlesStayProposals()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var accountId = await _brain.Factory.AccountIdAsync("admin");
        var (id, tracks) = await PlaylistAsync(admin, $"slow synth {Everything}");
        await MusicBrain.PatchAsync(admin, Url(id), new { videoTitle = "NEON | 1 Hour Mix", chaptersText = "00:00 Original Song\n01:00 Other Song" });

        var started = await MusicBrain.PostAsync(admin, Url(id, "/draft"), null, HttpStatusCode.Accepted);
        Assert.Equal("Queued", started.GetProperty("publication").GetProperty("draft").GetProperty("state").GetString());
        var taskId = started.GetProperty("publication").GetProperty("draft").GetProperty("taskId").GetGuid();
        var done = await MusicBrain.WaitAsync(admin, id, "draft");

        // titles: filtered (forbidden originals, the source title, duplicates), kept as proposals; the titles of the tracks do not change
        var listed = done.GetProperty("tracks");
        Assert.All(listed.EnumerateArray(), t => Assert.Equal(new[] { "Chrome Dawn", "Night Pulse", "Glass Rain" }, t.GetProperty("titleProposals").EnumerateArray().Select(x => x.GetString())));
        Assert.Equal(new[] { "Original Song", "Other Song" }, MusicBrain.Titles(listed));
        var publication = done.GetProperty("publication");
        Assert.Equal(new[] { "Chrome Dawn", "Night Pulse", "Glass Rain" }, publication.GetProperty("videoTitleProposals").EnumerateArray().Select(x => x.GetString()));
        // scene and description are written to the playlist
        Assert.Equal("A neon road at dusk", publication.GetProperty("scenePrompt").GetString());
        Assert.Equal("Neon pulses slowly", publication.GetProperty("motionPrompt").GetString());
        Assert.Equal(
            "NEON | 1 Hour Mix\n\nPara one.\n\nPara two.\n\n\U0001F4FB Playlist:\n00:00 Original Song\n01:00 Other Song\n\nPerfect for: night drives, focus",
            publication.GetProperty("description").GetString());

        // the task: Batch, music module, finished; the lease of the LLM engine is freed
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("music", task.GetProperty("module").GetString());
        Assert.Equal("draft", task.GetProperty("kind").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        var result = JsonDocument.Parse(task.GetProperty("resultJson").GetString()!).RootElement;
        Assert.Equal(new[] { "trackTitles", "videoTitles", "scene", "description" }, result.GetProperty("parts").EnumerateArray().Select(x => x.GetString()));
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.EngineId == "fake-engine");

        // five calls (two tracks, the video title, the scene, the description), each through the in-process client for this account
        // with temperature 0.9, a JSON answer and no thinking
        var calls = _calls.ToArray();
        Assert.Equal(5, calls.Length);
        Assert.All(calls, c =>
        {
            Assert.Equal(accountId, c.Account);
            Assert.Equal(new LlmOptions { Temperature = 0.9f, Json = true, ReasoningOff = true }, c.Options);
            Assert.Equal(["system", "user"], c.Messages.Select(m => m.role));
        });
        var first = calls[0].Messages;
        Assert.Equal("Track 1 of 2 to rename.\nSound notes: slow synth " + Everything, first[1].text);
        Assert.Contains("distinct English titles of 1 to 4 words", first[0].text, StringComparison.Ordinal);
        Assert.Contains("\"Original Song\", \"Other Song\", \"Original Mix 1986\"", first[0].text, StringComparison.Ordinal);
        Assert.Contains("Track 2 of 2", calls[1].Messages[1].text, StringComparison.Ordinal);
        Assert.Contains("a pipe", calls[2].Messages[0].text, StringComparison.Ordinal);
        Assert.Contains("Video title: NEON | 1 Hour Mix", calls[3].Messages[1].text, StringComparison.Ordinal);
        Assert.Contains("Original video description (forbidden", calls[4].Messages[0].text, StringComparison.Ordinal);
        Assert.Contains("Its description", calls[4].Messages[0].text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task OnlyTheAskedPartsAndTracksAreDraftedAndAnUnusableAnswerFailsAfterThreeAttempts()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, tracks) = await PlaylistAsync(admin, $"s {Everything}");

        await MusicBrain.PostAsync(admin, Url(id, "/draft"), new { parts = new[] { "scene" } }, HttpStatusCode.Accepted);
        var done = await MusicBrain.WaitAsync(admin, id, "draft");
        Assert.Equal("A neon road at dusk", done.GetProperty("publication").GetProperty("scenePrompt").GetString());
        Assert.Equal(0, done.GetProperty("publication").GetProperty("videoTitleProposals").GetArrayLength());
        Assert.Single(_calls);

        _calls.Clear();
        await MusicBrain.PostAsync(admin, Url(id, "/draft"), new { parts = new[] { "TRACKTITLES" }, trackIds = new[] { tracks[1] } }, HttpStatusCode.Accepted);
        var one = await MusicBrain.WaitAsync(admin, id, "draft");
        Assert.Equal(0, one.GetProperty("tracks")[0].GetProperty("titleProposals").GetArrayLength());
        Assert.Equal(3, one.GetProperty("tracks")[1].GetProperty("titleProposals").GetArrayLength());
        Assert.Single(_calls);

        // the model answers without JSON: three attempts, then the drafting fails with a message, and what was saved stays
        _calls.Clear();
        await MusicBrain.PatchAsync(admin, Url(id, $"/tracks/{tracks[0]}"), new { notes = "plain notes" });
        var failedStart = await MusicBrain.PostAsync(admin, Url(id, "/draft"), new { parts = new[] { "trackTitles" }, trackIds = new[] { tracks[0] } }, HttpStatusCode.Accepted);
        var failed = await MusicBrain.WaitAsync(admin, id, "draft", "Failed");
        Assert.Contains("usable answer", MusicBrain.Job(failed, "draft").GetProperty("error").GetString(), StringComparison.Ordinal);
        Assert.Equal(3, _calls.Count);
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failedStart.GetProperty("publication").GetProperty("draft").GetProperty("taskId").GetGuid()}");
        Assert.Equal("Failed", task.GetProperty("state").GetString());
        Assert.Equal(3, failed.GetProperty("tracks")[1].GetProperty("titleProposals").GetArrayLength());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
    }

    [Fact]
    public async Task ABadDraftRequestIsRefusedBeforeAnyTaskExists()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var empty = (await MusicBrain.CreateAsync(admin)).GetProperty("id").GetGuid();
        await MusicBrain.PostAsync(admin, Url(empty, "/draft"), null, HttpStatusCode.Conflict);
        await MusicBrain.PostAsync(admin, Url(empty, "/draft"), new { parts = new[] { "bogus" } }, HttpStatusCode.BadRequest);

        var (id, _) = await PlaylistAsync(admin, "n");
        await MusicBrain.PostAsync(admin, Url(id, "/draft"), new { trackIds = new[] { Guid.NewGuid() } }, HttpStatusCode.NotFound);
        var tasks = await admin.GetFromJsonAsync<JsonElement>("/api/tasks");
        Assert.Equal(0, tasks.GetArrayLength());
        Assert.Empty(_calls);

        // a description needs no track
        var texts = await MusicBrain.PostAsync(admin, Url(empty, "/draft"), new { parts = new[] { "description" } }, HttpStatusCode.Accepted);
        Assert.Equal("Queued", texts.GetProperty("publication").GetProperty("draft").GetProperty("state").GetString());
        await MusicBrain.WaitAsync(admin, empty, "draft", "Failed");
    }
}

/// <summary>What <see cref="LlmOptions"/> become on the wire: sampling, stop, reasoning effort and the JSON instruction.</summary>
public sealed class LlmOptionsTests
{
    [Fact]
    public async Task TheOptionsReachTheEngineAsTemperatureStopReasoningAndAJsonInstruction()
    {
        using var brain = new ServeurIa.Tests.Llm.LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var account = await brain.Factory.AccountIdAsync("admin");
        await using var scope = brain.Factory.Services.CreateAsyncScope();
        var client = scope.ServiceProvider.GetRequiredService<ILlmClient>();

        async Task<JsonElement> Ask(IReadOnlyList<(string, string)> messages, LlmOptions? options) =>
            JsonDocument.Parse(string.Concat(await client.CompleteAsync(account, null, messages, 200, options).ToListAsync())).RootElement.Clone();

        // the fake answers "[fake:request]" with a JSON description of what it received
        var plain = await Ask([("user", "[fake:request]")], null);
        Assert.Equal(JsonValueKind.Null, plain.GetProperty("temperature").ValueKind);
        Assert.Equal(0, plain.GetProperty("stop").GetArrayLength());
        Assert.Equal("", plain.GetProperty("reasoning").GetString());
        Assert.Equal("", plain.GetProperty("system").GetString());

        var options = new LlmOptions { Temperature = 0.3f, Json = true, ReasoningOff = true, Stop = ["END", "###"] };
        var set = await Ask([("system", "be brief"), ("user", "[fake:request]")], options);
        Assert.Equal(0.3, set.GetProperty("temperature").GetDouble(), 3);
        Assert.Equal(new[] { "END", "###" }, set.GetProperty("stop").EnumerateArray().Select(x => x.GetString()));
        Assert.Equal("none", set.GetProperty("reasoning").GetString());
        // one system message: the caller's, then the JSON instruction
        Assert.Equal("be brief\n\n" + LlmJson.Instruction, set.GetProperty("system").GetString());

        var noSystem = await Ask([("user", "[fake:request]")], new LlmOptions { Json = true });
        Assert.Equal(LlmJson.Instruction, noSystem.GetProperty("system").GetString());
        Assert.Equal("", noSystem.GetProperty("reasoning").GetString());
        Assert.True(await brain.WaitUntilLeasesAreFreeAsync());
    }
}
