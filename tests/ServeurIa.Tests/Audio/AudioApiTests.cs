using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Llm;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Modules.Audio.Pipeline;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Audio;

/// <summary>
/// The whole brain on a simulated two-card host. The audio and llm engines are the real FakeEngine process, started by the
/// real scheduler. The fake audio engine answers "hello world" with two speakers, whose first (SPEAKER_00) says everything
/// and has a 1 s voice print, so the speech threshold is lowered to 0.5 s here.
/// </summary>
public sealed class AudioApiTests : IDisposable
{
    private readonly BrainFactory _factory;
    private readonly ConcurrentQueue<(Type Implementation, Guid Account)> _llmCalls = new();

    public AudioApiTests()
    {
        _factory = new BrainFactory(configure: s =>
        {
            // Spy on the ILlmClient the LLM module registered: the audio summary must reach the engine through it.
            var registered = s.Last(d => d.ServiceType == typeof(ILlmClient));
            s.Remove(registered);
            s.AddScoped<ILlmClient>(sp => new SpyLlmClient((ILlmClient)ActivatorUtilities.CreateInstance(sp, registered.ImplementationType!), _llmCalls));
            s.AddSingleton<IHostProbe>(new FakeHostProbe(2));
            s.Configure<AudioOptions>(o => o.MinSpeechSeconds = 0.5);
        });
        // The host builds lazily on first use, after the manifests are in place.
        WriteManifest("voice", "audio");
        WriteManifest("fake-llm", "llm");
    }

    public void Dispose() => _factory.Dispose();

    private void WriteManifest(string id, string module, params (string Old, string New)[] edits)
    {
        var dir = Path.Combine(_factory.EnginesDir, id);
        Directory.CreateDirectory(dir);
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        var yaml = File.ReadAllText(Path.Combine(FakeEngineProcess.BinDir, "engine.yaml"))
            .Replace("id: fake-engine", $"id: {id}", StringComparison.Ordinal)
            .Replace("module: llm", $"module: {module}", StringComparison.Ordinal)
            .Replace("{engineDir}", bin, StringComparison.Ordinal);
        foreach (var (old, replacement) in edits)
        {
            yaml = yaml.Replace(old, replacement, StringComparison.Ordinal);
        }

        File.WriteAllText(Path.Combine(dir, "engine.yaml"), yaml);
    }

    /// <summary>A manifest model the fake engine never loads; it only has to be declared (the router reads the catalog).</summary>
    private static (string, string) Model(string id) =>
        ("models: []", $"models:\n  - id: {id}\n    repo: test/{id}\n    revision: main\n    license: {{ id: mit }}\n    files:\n      - {{ path: m.bin, bytes: 1, sha256: {new string('0', 64)} }}");

    /// <summary>Declares the Drama 3 engine as the real one will be: module audio, both cards, model <c>drama-3</c>.</summary>
    private void WriteDrama() =>
        WriteManifest("drama", "audio", ("gpus: { min: 0, max: 1 }", "gpus: { min: 2, max: 2 }"), Model("drama-3"));

    private static async Task<Guid> ReferenceVoiceAsync(HttpClient client)
    {
        using var voice = new MultipartFormDataContent
        {
            { new StringContent("Narrator"), "name" },
            { new StringContent("Hello, this is me."), "text" },
            { new StringContent("true"), "consent" },
            { new ByteArrayContent(Encoding.ASCII.GetBytes("RIFFxxxx")), "file", "ref.wav" },
        };
        return (await Json(await client.PostAsync("/api/audio/voices", voice))).GetProperty("id").GetGuid();
    }

    private static async Task<string[]> EngineIdsAsync(HttpClient client) =>
        [.. (await client.GetFromJsonAsync<JsonElement>("/api/scheduler")).GetProperty("instances").EnumerateArray().Select(i => i.GetProperty("engineId").GetString()!).Order()];

    private static MultipartFormDataContent Form(string fileName = "meeting.wav", params (string Key, string Value)[] fields)
    {
        var form = new MultipartFormDataContent();
        var file = new ByteArrayContent(new byte[2048]);
        file.Headers.ContentType = new("audio/wav");
        form.Add(file, "file", fileName);
        foreach (var (key, value) in fields)
        {
            form.Add(new StringContent(value), key);
        }

        return form;
    }

    private static async Task<JsonElement> Json(HttpResponseMessage response)
    {
        var text = await response.Content.ReadAsStringAsync();
        Assert.True(response.IsSuccessStatusCode, $"{(int)response.StatusCode}: {text}");
        return JsonDocument.Parse(text).RootElement.Clone();
    }

    private static async Task<JsonElement> WaitTranscriptionAsync(HttpClient client, Guid id, string status = "Succeeded")
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(async () =>
            {
                last = await client.GetFromJsonAsync<JsonElement>($"/api/audio/transcriptions/{id}");
                return last.GetProperty("status").GetString() == status;
            },
            seconds: 90),
            $"transcription never reached {status}: {last}");
        return last;
    }

    private static async Task<(Guid Transcription, Guid Task)> UploadAsync(HttpClient client, params (string, string)[] fields)
    {
        using var form = Form(fields: fields);
        var accepted = await client.PostAsync("/api/audio/transcriptions", form);
        Assert.Equal(HttpStatusCode.Accepted, accepted.StatusCode);
        var body = await Json(accepted);
        return (body.GetProperty("transcriptionId").GetGuid(), body.GetProperty("taskId").GetGuid());
    }

    private async Task<HttpClient> UserAsync(HttpClient admin, string name)
    {
        await _factory.CreateAccountAsync(admin, name);
        return await _factory.LoginAsync(name);
    }

    [Fact]
    public async Task AFileIsTranscribedDiarizedAlignedAndTheTaskReportsProgress()
    {
        using var admin = await _factory.AdminAsync();

        var (id, taskId) = await UploadAsync(admin);
        var done = await WaitTranscriptionAsync(admin, id);

        Assert.Equal("meeting.wav", done.GetProperty("title").GetString());
        Assert.Equal("en", done.GetProperty("language").GetString());
        // "hello world" falls entirely in SPEAKER_00's turn; SPEAKER_01 said nothing and is not listed
        var turn = Assert.Single(done.GetProperty("turns").EnumerateArray());
        Assert.Equal("SPEAKER_00", turn.GetProperty("speaker").GetString());
        Assert.Equal("hello world", turn.GetProperty("text").GetString());
        var speaker = Assert.Single(done.GetProperty("speakers").EnumerateArray());
        Assert.True(speaker.GetProperty("canLearn").GetBoolean());
        Assert.Equal($"/api/audio/transcriptions/{id}/media", done.GetProperty("mediaUrl").GetString());

        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("audio", task.GetProperty("module").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        Assert.Contains(id.ToString(), task.GetProperty("resultJson").GetString());

        // the engine ran under the scheduler and its lease is back
        var scheduler = await admin.GetFromJsonAsync<JsonElement>("/api/scheduler");
        var instance = scheduler.GetProperty("instances").EnumerateArray().Single(i => i.GetProperty("engineId").GetString() == "voice");
        Assert.True(await BrainFactory.WaitUntil(async () =>
            (await admin.GetFromJsonAsync<JsonElement>("/api/scheduler")).GetProperty("instances").EnumerateArray()
                .Single(i => i.GetProperty("engineId").GetString() == "voice").GetProperty("activeLeases").GetInt32() == 0));
        Assert.NotEqual(0, instance.GetProperty("processId").GetInt32());

        var media = await admin.GetAsync($"/api/audio/transcriptions/{id}/media");
        Assert.Equal(2048, (await media.Content.ReadAsByteArrayAsync()).Length);
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/transcriptions") ?? []);
    }

    [Fact]
    public async Task WithoutDiarizationEveryWordIsUnattributed()
    {
        using var admin = await _factory.AdminAsync();

        var (id, _) = await UploadAsync(admin, ("diarize", "false"));
        var done = await WaitTranscriptionAsync(admin, id);

        Assert.Equal(JsonValueKind.Null, done.GetProperty("turns")[0].GetProperty("speaker").ValueKind);
        Assert.Empty(done.GetProperty("speakers").EnumerateArray());
    }

    [Fact]
    public async Task ExportRendersEveryFormatWithPersonNames()
    {
        using var admin = await _factory.AdminAsync();
        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        var assigned = await admin.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/SPEAKER_00", new { name = "Alice", addPrint = false, consent = false });
        Assert.Equal(HttpStatusCode.OK, assigned.StatusCode);

        async Task<string> Export(string format) => await admin.GetStringAsync($"/api/audio/transcriptions/{id}/export?format={format}");

        Assert.Equal("1\n00:00:00,000 --> 00:00:01,000\nAlice: hello world\n", await Export("srt"));
        Assert.Equal("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nAlice: hello world\n", await Export("vtt"));
        Assert.Equal("[00:00:00.00] Alice: hello world", await Export("dialogue"));
        Assert.Equal("hello world", await Export("text"));
        var json = JsonDocument.Parse(await Export("json")).RootElement;
        Assert.Equal("Alice", json.GetProperty("turns")[0].GetProperty("speaker").GetString());
        Assert.Equal("SPEAKER_00", json.GetProperty("turns")[0].GetProperty("speakerLabel").GetString());
        Assert.Equal(JsonValueKind.Null, json.GetProperty("turns")[0].GetProperty("words").ValueKind);
        var withWords = JsonDocument.Parse(await admin.GetStringAsync($"/api/audio/transcriptions/{id}/export?format=json&words=true")).RootElement;
        Assert.Equal(2, withWords.GetProperty("turns")[0].GetProperty("words").GetArrayLength());

        var response = await admin.GetAsync($"/api/audio/transcriptions/{id}/export?format=srt");
        Assert.Contains("attachment", response.Content.Headers.ContentDisposition?.ToString());
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.GetAsync($"/api/audio/transcriptions/{id}/export?format=docx")).StatusCode);
    }

    [Fact]
    public async Task AVoiceIsLearnedWithConsentAndRecognisedInTheNextRecording()
    {
        using var admin = await _factory.AdminAsync();
        var (first, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, first);

        // no consent, no print
        var refused = await admin.PutAsJsonAsync($"/api/audio/transcriptions/{first}/speakers/SPEAKER_00", new { name = "Alice", addPrint = true, consent = false });
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? [new JsonElement()]);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PutAsJsonAsync($"/api/audio/transcriptions/{first}/speakers/SPEAKER_09", new { name = "X", addPrint = false, consent = false })).StatusCode);

        var learned = await Json(await admin.PutAsJsonAsync($"/api/audio/transcriptions/{first}/speakers/SPEAKER_00", new { name = "Alice", addPrint = true, consent = true }));
        Assert.Equal("Alice", learned.GetProperty("speakers")[0].GetProperty("name").GetString());
        var persons = await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? [];
        var alice = Assert.Single(persons);
        var print = Assert.Single(alice.GetProperty("prints").EnumerateArray());
        Assert.Equal("fake-audio", print.GetProperty("modelId").GetString());
        Assert.Equal(1.0, print.GetProperty("speechSeconds").GetDouble());
        Assert.True(print.GetProperty("consentAt").GetDateTimeOffset() > DateTimeOffset.UtcNow.AddMinutes(-5));

        var (second, _) = await UploadAsync(admin);
        var recognised = (await WaitTranscriptionAsync(admin, second)).GetProperty("speakers")[0];

        Assert.Equal("Alice", recognised.GetProperty("name").GetString());
        Assert.Equal(alice.GetProperty("id").GetGuid(), recognised.GetProperty("personId").GetGuid());
        Assert.True(recognised.GetProperty("score").GetDouble() > 0.99);

        // forgetting the voice stops recognition for later recordings
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/audio/persons/{alice.GetProperty("id").GetGuid()}/prints")).StatusCode);
        var (third, _) = await UploadAsync(admin);
        Assert.Equal(JsonValueKind.Null, (await WaitTranscriptionAsync(admin, third)).GetProperty("speakers")[0].GetProperty("personId").ValueKind);
    }

    [Fact]
    public async Task APrintCanBeAddedToAnExistingPersonFromATranscription()
    {
        using var admin = await _factory.AdminAsync();
        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        var created = await Json(await admin.PostAsJsonAsync("/api/audio/persons", new { name = "Bea", aliases = new[] { "B." } }));
        var personId = created.GetProperty("id").GetGuid();

        var body = new { transcriptionId = id, speaker = "SPEAKER_00", consent = true };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync($"/api/audio/persons/{personId}/prints", new { transcriptionId = id, speaker = "SPEAKER_00", consent = false })).StatusCode);
        var updated = await Json(await admin.PostAsJsonAsync($"/api/audio/persons/{personId}/prints", body));
        Assert.Equal(1, updated.GetProperty("prints").GetArrayLength());
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsJsonAsync("/api/audio/persons", new { name = "bea" })).StatusCode);

        var printId = updated.GetProperty("prints")[0].GetProperty("id").GetGuid();
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/audio/persons/{personId}/prints/{printId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/audio/persons/{personId}/prints/{printId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/audio/persons/{personId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/audio/persons/{personId}")).StatusCode);
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersRecordingsPeopleVoicesOrPrints()
    {
        using var admin = await _factory.AdminAsync();
        using var alice = await UserAsync(admin, "alice");
        using var bob = await UserAsync(admin, "bob");
        var (id, _) = await UploadAsync(alice);
        await WaitTranscriptionAsync(alice, id);
        var learned = await Json(await alice.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/SPEAKER_00", new { name = "Alice's friend", addPrint = true, consent = true }));
        var personId = learned.GetProperty("speakers")[0].GetProperty("personId").GetGuid();
        using var voice = new MultipartFormDataContent
        {
            { new StringContent("Narrator"), "name" },
            { new StringContent("Hello."), "text" },
            { new StringContent("true"), "consent" },
            { new ByteArrayContent(new byte[100]), "file", "ref.wav" },
        };
        var voiceId = (await Json(await alice.PostAsync("/api/audio/voices", voice))).GetProperty("id").GetGuid();

        // Bob sees nothing of it
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/audio/transcriptions") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/audio/voices") ?? [new JsonElement()]);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/audio/transcriptions/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/audio/transcriptions/{id}/media")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/audio/transcriptions/{id}/export?format=srt")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/audio/transcriptions/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/SPEAKER_00", new { name = "Mine now", addPrint = false, consent = false })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PutAsJsonAsync($"/api/audio/persons/{personId}", new { name = "Hijack" })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/audio/persons/{personId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/audio/persons/{personId}/prints")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.GetAsync($"/api/audio/voices/{voiceId}/audio")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/audio/voices/{voiceId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync("/api/audio/summaries", new { transcriptionId = id, style = "narrative" })).StatusCode);
        var bobPerson = await Json(await bob.PostAsJsonAsync("/api/audio/persons", new { name = "Bob's friend" }));
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync($"/api/audio/persons/{bobPerson.GetProperty("id").GetGuid()}/merge", new { intoId = personId })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync($"/api/audio/persons/{bobPerson.GetProperty("id").GetGuid()}/prints", new { transcriptionId = id, speaker = "SPEAKER_00", consent = true })).StatusCode);

        // and Bob's recording of the same voice is not recognised as Alice's friend
        var (bobTranscription, _) = await UploadAsync(bob);
        var speaker = (await WaitTranscriptionAsync(bob, bobTranscription)).GetProperty("speakers")[0];
        Assert.Equal(JsonValueKind.Null, speaker.GetProperty("personId").ValueKind);
        // Bob cannot read Alice's task either
        Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync($"/api/audio/transcriptions/{id}")).StatusCode);
        Assert.Single(await alice.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? []);
    }

    [Fact]
    public async Task APersonCanBeMergedIntoAnother()
    {
        using var admin = await _factory.AdminAsync();
        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        var learned = await Json(await admin.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/SPEAKER_00", new { name = "Bobby", addPrint = true, consent = true }));
        var bobby = learned.GetProperty("speakers")[0].GetProperty("personId").GetGuid();
        var robert = (await Json(await admin.PostAsJsonAsync("/api/audio/persons", new { name = "Robert" }))).GetProperty("id").GetGuid();

        var merged = await Json(await admin.PostAsJsonAsync($"/api/audio/persons/{bobby}/merge", new { intoId = robert }));

        Assert.Equal("Robert", merged.GetProperty("name").GetString());
        Assert.Equal("Bobby", merged.GetProperty("aliases")[0].GetString());
        Assert.Equal(1, merged.GetProperty("prints").GetArrayLength());
        var detail = await admin.GetFromJsonAsync<JsonElement>($"/api/audio/transcriptions/{id}");
        Assert.Equal("Robert", detail.GetProperty("speakers")[0].GetProperty("name").GetString());
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? []);
    }

    [Fact]
    public async Task ASummaryIsGeneratedByTheLlmEngineThroughTheScheduler()
    {
        using var admin = await _factory.AdminAsync();
        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        await admin.PutAsJsonAsync($"/api/audio/transcriptions/{id}/speakers/SPEAKER_00", new { name = "Alice", addPrint = false, consent = false });

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/audio/summaries", new { transcriptionId = id, style = "haiku" })).StatusCode);
        var accepted = await Json(await admin.PostAsJsonAsync("/api/audio/summaries", new { transcriptionId = id, style = "structured", language = "en" }));
        var taskId = accepted.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(async () =>
            (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString() is "Succeeded" or "Failed", seconds: 90));
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
        Assert.True(task.GetProperty("state").GetString() == "Succeeded", task.ToString());

        var summaries = await admin.GetFromJsonAsync<JsonElement[]>($"/api/audio/transcriptions/{id}/summaries") ?? [];
        var summary = Assert.Single(summaries);
        Assert.Equal("structured", summary.GetProperty("style").GetString());
        // the fake LLM echoes the end of the prompt: the transcript with the person's name
        Assert.StartsWith("echo:", summary.GetProperty("text").GetString());
        var scheduler = await admin.GetFromJsonAsync<JsonElement>("/api/scheduler");
        Assert.Contains(scheduler.GetProperty("instances").EnumerateArray(), i => i.GetProperty("engineId").GetString() == "fake-llm");

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/audio/summaries/{summary.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>($"/api/audio/transcriptions/{id}/summaries") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task TheAudioSummaryReachesTheEngineThroughTheCoreLlmClientImplementedByTheLlmModule()
    {
        // Audio only knows the Core interface, never the LLM module.
        Assert.DoesNotContain(typeof(ServeurIa.Modules.Audio.AudioModule).Assembly.GetReferencedAssemblies(), a => a.Name == "ServeurIa.Modules.Llm");

        using var admin = await _factory.AdminAsync();
        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        var accepted = await Json(await admin.PostAsJsonAsync("/api/audio/summaries", new { transcriptionId = id, style = "narrative", language = "en" }));
        var taskId = accepted.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(async () =>
            (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString() is "Succeeded" or "Failed", seconds: 90));

        var call = Assert.Single(_llmCalls);
        Assert.Equal("ServeurIa.Modules.Llm", call.Implementation.Assembly.GetName().Name);
        Assert.Equal(await _factory.AccountIdAsync("admin"), call.Account);
        var summary = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>($"/api/audio/transcriptions/{id}/summaries") ?? []);
        Assert.StartsWith("echo:", summary.GetProperty("text").GetString());
        var scheduler = await admin.GetFromJsonAsync<JsonElement>("/api/scheduler");
        Assert.Contains(scheduler.GetProperty("instances").EnumerateArray(), i => i.GetProperty("engineId").GetString() == "fake-llm");
    }

    private sealed class SpyLlmClient(ILlmClient inner, ConcurrentQueue<(Type, Guid)> calls) : ILlmClient
    {
        public IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default)
        {
            calls.Enqueue((inner.GetType(), Guid.Empty));
            return inner.CompleteAsync(model, messages, maxTokens, options, ct);
        }

        public IAsyncEnumerable<string> CompleteAsync(Guid accountId, string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default)
        {
            calls.Enqueue((inner.GetType(), accountId));
            return inner.CompleteAsync(accountId, model, messages, maxTokens, options, ct);
        }

        public Task<LlmReply> ChatAsync(Guid accountId, string? model, IReadOnlyList<LlmMessage> messages, IReadOnlyList<LlmTool> tools, string? toolChoice = null, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default) =>
            inner.ChatAsync(accountId, model, messages, tools, toolChoice, maxTokens, options, ct);
    }

    [Fact]
    public async Task AFailedEngineLeavesAFailedTranscription()
    {
        // The only audio engine is missing: nothing can run the request, so the transcription fails with the reason.
        Directory.Delete(Path.Combine(_factory.EnginesDir, "voice"), recursive: true);
        using var admin = await _factory.AdminAsync();

        var (id, taskId) = await UploadAsync(admin);
        var failed = await WaitTranscriptionAsync(admin, id, "Failed");

        Assert.False(string.IsNullOrWhiteSpace(failed.GetProperty("error").GetString()));
        Assert.Equal("Failed", (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString());
    }

    [Fact]
    public async Task UploadsAreValidated()
    {
        using var admin = await _factory.AdminAsync();

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/audio/transcriptions", new { })).StatusCode);
        using var noFile = new MultipartFormDataContent { { new StringContent("fr"), "language" } };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync("/api/audio/transcriptions", noFile)).StatusCode);
        using var noConsent = new MultipartFormDataContent
        {
            { new StringContent("Narrator"), "name" },
            { new StringContent("Hello."), "text" },
            { new ByteArrayContent(new byte[10]), "file", "ref.wav" },
        };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync("/api/audio/voices", noConsent)).StatusCode);
    }

    [Fact]
    public async Task ReferenceVoicesNeedConsentAndFeedSpeechSynthesis()
    {
        using var admin = await _factory.AdminAsync();
        using var voice = new MultipartFormDataContent
        {
            { new StringContent("Narrator"), "name" },
            { new StringContent("Hello, this is me."), "text" },
            { new StringContent("fr"), "language" },
            { new StringContent("true"), "consent" },
            { new ByteArrayContent(Encoding.ASCII.GetBytes("RIFFxxxx")), "file", "ref.wav" },
        };
        var created = await Json(await admin.PostAsync("/api/audio/voices", voice));
        Assert.Equal("fr", created.GetProperty("language").GetString());
        Assert.NotEqual(default, created.GetProperty("consentAt").GetDateTimeOffset());
        var id = created.GetProperty("id").GetGuid();
        Assert.Equal(8, (await admin.GetByteArrayAsync($"/api/audio/voices/{id}/audio")).Length);

        var speech = await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "kokoro", input = "Hello", voice = $"ref:{id}", response_format = "wav" });
        Assert.Equal(HttpStatusCode.OK, speech.StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "k", input = "Hello", voice = $"ref:{Guid.NewGuid()}" })).StatusCode);

        var builtin = await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/voices/builtin") ?? [];
        Assert.Equal("fake-voice", Assert.Single(builtin).GetProperty("id").GetString());

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/audio/voices/{id}")).StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/voices") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task SpeechFollowsTheOpenAiShape()
    {
        using var admin = await _factory.AdminAsync();
        using var key = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "audio"));

        var wav = await key.PostAsJsonAsync("/v1/audio/speech", new { model = "kokoro", input = "Hello world", voice = "fake-voice" });
        var bytes = await wav.Content.ReadAsByteArrayAsync();
        Assert.Equal("audio/wav", wav.Content.Headers.ContentType?.MediaType);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(bytes, 0, 4));
        Assert.Equal(44 + (3 * 4800), bytes.Length); // the fake engine sends 3 chunks of 100 ms at 24 kHz
        Assert.Equal(24000, BitConverter.ToInt32(bytes, 24));

        var pcm = await key.PostAsJsonAsync("/v1/audio/speech", new { model = "kokoro", input = "Hello", voice = "fake-voice", response_format = "pcm", speed = 1.2 });
        Assert.Equal("audio/pcm", pcm.Content.Headers.ContentType?.MediaType);
        Assert.Equal(3 * 4800, (await pcm.Content.ReadAsByteArrayAsync()).Length);

        var mp3 = await key.PostAsJsonAsync("/v1/audio/speech", new { model = "kokoro", input = "Hello", voice = "fake-voice", response_format = "mp3" });
        Assert.Equal(HttpStatusCode.BadRequest, mp3.StatusCode);
        var error = await Json2(mp3);
        Assert.Contains("mp3", error.GetProperty("error").GetProperty("message").GetString());
        Assert.Equal("invalid_request_error", error.GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(HttpStatusCode.BadRequest, (await key.PostAsJsonAsync("/v1/audio/speech", new { model = "kokoro", input = "", voice = "x" })).StatusCode);
    }

    [Fact]
    public async Task Drama3SpeechRunsOnTheDramaEngineAt44kHzAndQwenStaysOnVoice()
    {
        WriteDrama();
        using var admin = await _factory.AdminAsync();
        var reference = await ReferenceVoiceAsync(admin);

        // Cloning a reference voice, and the default voice (empty, or the model's own name).
        foreach (var voice in new[] { $"ref:{reference}", "", "drama-3" })
        {
            var wav = await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "drama-3", input = "Bonjour", voice });
            var bytes = await wav.Content.ReadAsByteArrayAsync();
            Assert.True(wav.IsSuccessStatusCode, Encoding.UTF8.GetString(bytes));
            Assert.Equal(44100, BitConverter.ToInt32(bytes, 24));
            Assert.Equal(44 + (3 * 4410 * 2), bytes.Length); // 3 chunks of 100 ms
        }

        Assert.Equal(["drama"], await EngineIdsAsync(admin));

        var pcm = await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "drama-3", input = "Bonjour", response_format = "pcm" });
        Assert.Equal("44100", Assert.Single(pcm.Headers.GetValues("X-Sample-Rate")));
        Assert.Equal(3 * 4410 * 2, (await pcm.Content.ReadAsByteArrayAsync()).Length);

        // Qwen3-TTS: the named model, its model ids and an absent model all go to the voice engine at 24 kHz, with the same header.
        foreach (var model in new[] { "qwen3-tts", "qwen3-tts-1.7b-base", null })
        {
            var wav = await (await admin.PostAsJsonAsync("/v1/audio/speech", new { model, input = "Hello", voice = "fake-voice" })).Content.ReadAsByteArrayAsync();
            Assert.Equal(24000, BitConverter.ToInt32(wav, 24));
        }

        var qwenPcm = await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "qwen3-tts", input = "Hello", voice = "fake-voice", response_format = "pcm" });
        Assert.Equal("24000", Assert.Single(qwenPcm.Headers.GetValues("X-Sample-Rate")));
        Assert.Contains("voice", await EngineIdsAsync(admin));
    }

    [Fact]
    public async Task Drama3RefusesWhatItCannotDoWithAnError400()
    {
        WriteDrama();
        using var admin = await _factory.AdminAsync();

        async Task<string> Refused(object body)
        {
            var response = await admin.PostAsJsonAsync("/v1/audio/speech", body);
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
            return (await Json2(response)).GetProperty("error").GetProperty("message").GetString()!;
        }

        // Built-in Qwen voices do not exist on Drama: the error says what is valid.
        var builtin = await Refused(new { model = "drama-3", input = "Hi", voice = "fake-voice" });
        Assert.Contains("ref:<id>", builtin);
        Assert.Contains("drama-3", builtin);
        Assert.Contains("ref:", await Refused(new { model = "drama-3", input = "Hi", voice = "qwen3-voice-design" }));
        Assert.Contains("speed", await Refused(new { model = "drama-3", input = "Hi", speed = 1.2 }));
        Assert.Contains("instructions", await Refused(new { model = "drama-3", input = "Hi", instructions = "calm" }));
        Assert.Contains("1 to 4096", await Refused(new { model = "drama-3", input = "" }));
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "drama-3", input = "Hi", voice = $"ref:{Guid.NewGuid()}" })).StatusCode);
        // speed 1 is the same as no speed
        Assert.Equal(HttpStatusCode.OK, (await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "drama-3", input = "Hi", speed = 1 })).StatusCode);

        // The Qwen rules are unchanged: VoiceDesign needs a description, and only VoiceDesign takes one.
        Assert.Contains("VoiceDesign", await Refused(new { model = "qwen3-tts", input = "Hi", voice = "qwen3-voice-design" }));
        Assert.Contains("VoiceDesign", await Refused(new { input = "Hi", voice = "fake-voice", instructions = "calm" }));
        Assert.Equal(HttpStatusCode.OK, (await admin.PostAsJsonAsync("/v1/audio/speech", new { input = "Hi", voice = "qwen3-voice-design", instructions = "calm" })).StatusCode);
    }

    [Fact]
    public async Task Drama3IsUnavailableWithoutItsEngine()
    {
        using var admin = await _factory.AdminAsync();

        var response = await admin.PostAsJsonAsync("/v1/audio/speech", new { model = "drama-3", input = "Hi" });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        Assert.Contains("drama-3", (await Json2(response)).GetProperty("error").GetProperty("message").GetString());
    }

    [Fact]
    public async Task TheSpeechModelsListTheDeclaredFamiliesWithTheirCapabilities()
    {
        WriteManifest("voice", "audio", Model("qwen3-tts-1.7b-base"));
        WriteDrama();
        using var admin = await _factory.AdminAsync();

        var models = await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/models") ?? [];

        Assert.Equal(["qwen3-tts", "drama-3"], models.Select(m => m.GetProperty("id").GetString()));
        var drama = models[1];
        Assert.Equal("drama", drama.GetProperty("engineId").GetString());
        Assert.Equal(44100, drama.GetProperty("sampleRate").GetInt32());
        Assert.True(drama.GetProperty("cloning").GetBoolean());
        Assert.False(drama.GetProperty("builtinVoices").GetBoolean());
        Assert.False(drama.GetProperty("instructions").GetBoolean());
        var qwen = models[0];
        Assert.Equal("voice", qwen.GetProperty("engineId").GetString());
        Assert.Equal(24000, qwen.GetProperty("sampleRate").GetInt32());
        Assert.True(qwen.GetProperty("builtinVoices").GetBoolean());
        Assert.True(qwen.GetProperty("instructions").GetBoolean());
    }

    [Fact]
    public async Task TranscriptionAndVoiceListsStayOnTheVoiceEngineWithDramaInTheCatalog()
    {
        // "drama" sorts before "voice": a request that names no engine would have taken it.
        WriteDrama();
        using var admin = await _factory.AdminAsync();

        var (id, _) = await UploadAsync(admin);
        await WaitTranscriptionAsync(admin, id);
        var builtin = await admin.GetFromJsonAsync<JsonElement[]>("/api/audio/voices/builtin") ?? [];

        Assert.Equal("fake-voice", Assert.Single(builtin).GetProperty("id").GetString());
        Assert.Equal(["voice"], await EngineIdsAsync(admin));
    }

    [Fact]
    public async Task TranscriptionsFollowTheOpenAiShape()
    {
        using var admin = await _factory.AdminAsync();
        using var key = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "audio"), bearer: false);

        async Task<HttpResponseMessage> Post(params (string, string)[] fields)
        {
            using var form = Form("talk.mp3", fields);
            return await key.PostAsync("/v1/audio/transcriptions", form);
        }

        Assert.Equal("hello world", (await Json(await Post(("model", "whisper-1")))).GetProperty("text").GetString());
        Assert.Equal("hello world", await (await Post(("model", "whisper-1"), ("response_format", "text"))).Content.ReadAsStringAsync());
        Assert.Equal("1\n00:00:00,000 --> 00:00:01,000\nhello world\n", await (await Post(("response_format", "srt"))).Content.ReadAsStringAsync());
        Assert.StartsWith("WEBVTT", await (await Post(("response_format", "vtt"))).Content.ReadAsStringAsync());

        var verbose = await Json(await Post(("response_format", "verbose_json"), ("timestamp_granularities[]", "word")));
        Assert.Equal("transcribe", verbose.GetProperty("task").GetString());
        Assert.Equal("en", verbose.GetProperty("language").GetString());
        Assert.Equal(1.0, verbose.GetProperty("duration").GetDouble());
        Assert.Equal("hello", verbose.GetProperty("words")[0].GetProperty("word").GetString());
        Assert.False(verbose.TryGetProperty("segments", out _)); // only words were asked for
        var withSegments = await Json(await Post(("response_format", "verbose_json")));
        Assert.Equal("hello world", withSegments.GetProperty("segments")[0].GetProperty("text").GetString());

        var bad = await Post(("response_format", "docx"));
        Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        Assert.Contains("docx", (await Json2(bad)).GetProperty("error").GetProperty("message").GetString());
        using var empty = new MultipartFormDataContent();
        Assert.Equal(HttpStatusCode.BadRequest, (await key.PostAsync("/v1/audio/transcriptions", empty)).StatusCode);

        // the upload is not kept
        var media = Path.Combine(_factory.DataDir, "media");
        Assert.Empty(Directory.EnumerateFiles(media, "*", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task OnlyKeysWithTheAudioScopeReachTheAudioRoutes()
    {
        using var admin = await _factory.AdminAsync();
        using var llm = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "llm"));
        using var audio = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "audio"));
        using var anonymous = _factory.NewClient();

        foreach (var path in new[] { "/api/audio/persons", "/api/audio/transcriptions", "/api/audio/voices" })
        {
            Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync(path)).StatusCode);
            Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync(path)).StatusCode);
            Assert.Equal(HttpStatusCode.OK, (await audio.GetAsync(path)).StatusCode);
        }

        using var form = Form();
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsync("/v1/audio/transcriptions", form)).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/v1/audio/speech", new { input = "x", voice = "v" })).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.PostAsJsonAsync("/v1/audio/speech", new { input = "x", voice = "v" })).StatusCode);
    }

    [Fact]
    public async Task APublicKeyCanRunTheNativePipelineToo()
    {
        using var admin = await _factory.AdminAsync();
        using var audio = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "audio"));

        var (id, _) = await UploadAsync(audio);

        Assert.Equal("Succeeded", (await WaitTranscriptionAsync(audio, id)).GetProperty("status").GetString());
    }

    private static async Task<JsonElement> Json2(HttpResponseMessage response) =>
        JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.Clone();
}
