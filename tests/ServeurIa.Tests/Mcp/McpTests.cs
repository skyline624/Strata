using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Mcp;

/// <summary>
/// The MCP client of the official SDK against the whole brain on a simulated two-card host. The llm and audio engines are the
/// real FakeEngine process, started by the real scheduler.
/// </summary>
public sealed class McpTests : IDisposable
{
    private static readonly string[] AllTools =
    [
        "chat", "list_models", "transcribe", "summarize", "speak", "list_persons", "scheduler_status", "list_profiles", "switch_profile", "stop_engine",
    ];

    private readonly BrainFactory _factory;
    private readonly string _outside = Path.Combine(Path.GetTempPath(), $"sia-mcp-outside-{Guid.NewGuid():N}.wav");

    public McpTests()
    {
        _factory = new BrainFactory(configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));
        WriteManifest("voice", "audio");
        WriteManifest("fake-llm", "llm");
    }

    public void Dispose()
    {
        _factory.Dispose();
        File.Delete(_outside);
    }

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

    private async Task<McpClient> ConnectAsync(string key)
    {
        var http = _factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", key);
        return await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));
    }

    private async Task<string> AdminKeyAsync(params string[] scopes)
    {
        using var admin = await _factory.AdminAsync();
        return await _factory.CreateKeyAsync(admin, scopes);
    }

    private static string Text(CallToolResult result) => string.Concat(result.Content.OfType<TextContentBlock>().Select(b => b.Text));

    private static Dictionary<string, object?> Args(params (string, object?)[] pairs) => pairs.ToDictionary(p => p.Item1, p => p.Item2);

    /// <summary>The refusal of a call, whether the SDK reports it as an exception or as an error result.</summary>
    private static async Task<string> RefusalAsync(McpClient client, string tool, Dictionary<string, object?> args)
    {
        try
        {
            var result = await client.CallToolAsync(tool, args);
            Assert.True(result.IsError, $"{tool} was not refused: {Text(result)}");
            return Text(result);
        }
        catch (McpException e)
        {
            return e.Message;
        }
    }

    [Fact]
    public async Task AFullKeyListsEveryToolWithItsSchema()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm", "audio", "admin"));

        var tools = await client.ListToolsAsync();

        Assert.Equal(AllTools.Order(), tools.Select(t => t.Name).Order());
        Assert.All(tools, t => Assert.False(string.IsNullOrWhiteSpace(t.Description)));
        var chat = tools.Single(t => t.Name == "chat").JsonSchema;
        Assert.Equal(["max_tokens", "messages", "model", "prompt"], chat.GetProperty("properties").EnumerateObject().Select(p => p.Name).Order());
        var transcribe = tools.Single(t => t.Name == "transcribe").JsonSchema;
        Assert.Contains("audio_base64", transcribe.GetProperty("properties").EnumerateObject().Select(p => p.Name));
    }

    [Fact]
    public async Task ChatAnswersThroughTheSchedulerAndTheFakeEngine()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm"));

        var chat = await client.CallToolAsync("chat", Args(("prompt", "hello there")));
        var conversation = await client.CallToolAsync("chat", Args(
            ("messages", new[] { new { role = "system", content = "be brief" }, new { role = "user", content = "ping" } }),
            ("model", "fake-llm")));
        var capped = await client.CallToolAsync("chat", Args(("prompt", "one two three four"), ("max_tokens", 2)));

        Assert.Equal("echo: hello there", Text(chat));
        Assert.Equal("echo: ping", Text(conversation));
        Assert.Equal("echo: one", Text(capped));
        // once the engine runs, its model is listed
        Assert.Contains("fake-llm", Text(await client.CallToolAsync("list_models")));
        var scheduled = _factory.Services.GetRequiredService<IScheduler>().Snapshot.Instances;
        Assert.Contains(scheduled, i => i.EngineId == "fake-llm" && i.ProcessId > 0);
    }

    [Fact]
    public async Task ChatValidatesItsArguments()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm"));

        Assert.Contains("prompt", await RefusalAsync(client, "chat", Args()));
        Assert.Contains("roles", await RefusalAsync(client, "chat", Args(("messages", new[] { new { role = "robot", content = "x" } }))));
        Assert.Contains("fake-model", await RefusalAsync(client, "chat", Args(("prompt", "x"), ("model", "fake-model"))), StringComparison.Ordinal);
    }

    [Fact]
    public async Task TranscribeSummarizeAndSpeakRunOnTheFakeEngine()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm", "audio"));

        var transcribed = await client.CallToolAsync("transcribe", Args(("audio_base64", Convert.ToBase64String(new byte[2048])), ("file_name", "meeting.wav")));
        var body = transcribed.StructuredContent!.Value;

        Assert.NotEqual(true, transcribed.IsError);
        Assert.Equal("hello world", body.GetProperty("text").GetString());
        Assert.Equal("meeting.wav", body.GetProperty("title").GetString());
        Assert.Equal("en", body.GetProperty("language").GetString());
        var turn = Assert.Single(body.GetProperty("turns").EnumerateArray());
        Assert.Equal("SPEAKER_00", turn.GetProperty("speaker").GetString());
        Assert.Equal("SPEAKER_00", Assert.Single(body.GetProperty("speakers").EnumerateArray()).GetProperty("label").GetString());

        var summarized = await client.CallToolAsync("summarize", Args(("transcription_id", body.GetProperty("id").GetGuid()), ("style", "narrative"), ("language", "en")));
        Assert.NotEqual(true, summarized.IsError);
        Assert.StartsWith("echo:", summarized.StructuredContent!.Value.GetProperty("text").GetString());

        var spoken = await client.CallToolAsync("speak", Args(("text", "Hello."), ("voice", "fake-voice")));
        var audio = Assert.Single(spoken.Content.OfType<AudioContentBlock>());
        Assert.Equal("audio/wav", audio.MimeType);
        Assert.Equal("RIFF", System.Text.Encoding.ASCII.GetString(audio.DecodedData.Span[..4]));
        Assert.Equal(44 + (3 * 2400 * 2), audio.DecodedData.Length);

        Assert.Empty(((await client.CallToolAsync("list_persons")).StructuredContent!.Value.GetProperty("persons")).EnumerateArray());
    }

    [Fact]
    public async Task TranscribeReadsFilesOnlyUnderAnAllowedMediaFolder()
    {
        var key = await AdminKeyAsync("mcp", "audio");
        await File.WriteAllBytesAsync(_outside, new byte[2048]);
        await using var client = await ConnectAsync(key);

        Assert.Contains("allowed media folder", await RefusalAsync(client, "transcribe", Args(("path", _outside))));
        Assert.Contains("allowed media folder", await RefusalAsync(client, "transcribe", Args(("path", Path.Combine(_factory.DataDir, "media", "..", "serveur-ia.db")))));
        Assert.Contains("exactly one", await RefusalAsync(client, "transcribe", Args()));
        Assert.Contains("base64", await RefusalAsync(client, "transcribe", Args(("audio_base64", "***"))));

        var account = await _factory.AccountIdAsync("admin");
        var mine = Path.Combine(_factory.DataDir, "media", account.ToString(), "mine.wav");
        Directory.CreateDirectory(Path.GetDirectoryName(mine)!);
        await File.WriteAllBytesAsync(mine, new byte[2048]);
        var ok = await client.CallToolAsync("transcribe", Args(("path", mine), ("diarize", false)));
        Assert.Equal("hello world", ok.StructuredContent!.Value.GetProperty("text").GetString());
    }

    [Fact]
    public async Task AKeyWithoutTheMcpScopeCannotConnect()
    {
        var llmOnly = await AdminKeyAsync("llm", "audio", "admin");

        var e = await Assert.ThrowsAnyAsync<Exception>(async () => await ConnectAsync(llmOnly));

        Assert.Contains("403", e.ToString());
        var anonymous = _factory.CreateClient();
        Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.PostAsync("/mcp", new StringContent("{}", System.Text.Encoding.UTF8, "application/json"))).StatusCode);
    }

    [Fact]
    public async Task ToolsNeedTheScopeOfTheirModuleOnTopOfMcp()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm"));

        var tools = (await client.ListToolsAsync()).Select(t => t.Name).Order().ToList();
        var refusal = await RefusalAsync(client, "transcribe", Args(("audio_base64", Convert.ToBase64String(new byte[64]))));

        // llm tools and the host tools are open to this key; audio tools are hidden from it and refused, and nothing was started
        Assert.Equal(["chat", "list_models", "list_profiles", "scheduler_status"], tools);
        Assert.NotEmpty(refusal);
        Assert.DoesNotContain(Instances(), i => i.EngineId == "voice");
        Assert.NotEmpty(await RefusalAsync(client, "speak", Args(("text", "hi"))));
        Assert.NotEmpty(await RefusalAsync(client, "list_persons", Args()));
    }

    private IReadOnlyList<PlacedInstance> Instances() =>
        _factory.Services.GetRequiredService<IScheduler>().Snapshot.Instances;

    [Fact]
    public async Task SwitchProfileNeedsTheAdminScopeOnAnAdminAccount()
    {
        using var admin = await _factory.AdminAsync();
        var adminKeyWithoutScope = await _factory.CreateKeyAsync(admin, "mcp", "llm");
        var adminKey = await _factory.CreateKeyAsync(admin, "mcp", "admin");

        // an admin's key without the admin scope is refused; a user cannot even create a key with that scope
        await using (var client = await ConnectAsync(adminKeyWithoutScope))
        {
            Assert.DoesNotContain(await client.ListToolsAsync(), t => t.Name == "switch_profile");
            Assert.NotEmpty(await RefusalAsync(client, "switch_profile", Args(("name", "normal"))));
        }

        await _factory.CreateAccountAsync(admin, "bob");
        using var bob = await _factory.LoginAsync("bob");
        Assert.Equal(HttpStatusCode.BadRequest, (await bob.PostAsJsonAsync("/api/keys", new { name = "k", scopes = new[] { "mcp", "admin" } })).StatusCode);

        await using var allowed = await ConnectAsync(adminKey);
        Assert.Contains(await allowed.ListToolsAsync(), t => t.Name == "switch_profile");
        var switched = await allowed.CallToolAsync("switch_profile", Args(("name", "normal")));
        Assert.Equal("normal", switched.StructuredContent!.Value.GetProperty("active").GetString());
        Assert.Contains("nope", await RefusalAsync(allowed, "switch_profile", Args(("name", "nope"))), StringComparison.Ordinal);
    }

    [Fact]
    public async Task SpeakTakesTheSpeechModelLikeTheHttpRoute()
    {
        // The host builds lazily, after the manifests are in place.
        WriteManifest(
            "drama",
            "audio",
            ("gpus: { min: 0, max: 1 }", "gpus: { min: 2, max: 2 }"),
            ("models: []", $"models:\n  - id: drama-3\n    repo: test/drama-3\n    revision: main\n    license: {{ id: mit }}\n    files:\n      - {{ path: m.bin, bytes: 1, sha256: {new string('0', 64)} }}"));
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "audio"));

        var spoken = await client.CallToolAsync("speak", Args(("text", "Bonjour"), ("model", "drama-3")));
        var wav = Assert.Single(spoken.Content.OfType<AudioContentBlock>()).DecodedData;
        Assert.Equal(44100, BitConverter.ToInt32(wav.Span.Slice(24, 4)));
        Assert.Equal(44 + (3 * 4410 * 2), wav.Length);
        Assert.Contains("speed", await RefusalAsync(client, "speak", Args(("text", "Bonjour"), ("model", "drama-3"), ("speed", 1.5))), StringComparison.Ordinal);
        Assert.Contains("fake-voice", await RefusalAsync(client, "speak", Args(("text", "Bonjour"), ("model", "drama-3"), ("voice", "fake-voice"))), StringComparison.Ordinal);
    }

    [Fact]
    public async Task HostToolsReportTheSchedulerAndTheProfiles()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp"));

        var status = (await client.CallToolAsync("scheduler_status")).StructuredContent!.Value;
        var profiles = (await client.CallToolAsync("list_profiles")).StructuredContent!.Value;

        Assert.Equal("normal", status.GetProperty("activeProfile").GetString());
        Assert.Equal(2, status.GetProperty("gpus").GetArrayLength());
        var normal = Assert.Single(profiles.GetProperty("profiles").EnumerateArray());
        Assert.True(normal.GetProperty("active").GetBoolean());
    }

    [Fact]
    public async Task StopEngineUnloadsAnIdleEngineAndRefusesOneInUse()
    {
        await using var client = await ConnectAsync(await AdminKeyAsync("mcp", "llm", "admin"));
        await client.CallToolAsync("chat", Args(("prompt", "hello")));
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(Instances() is [{ Leases: 0 }])));
        var id = Instances().Single().Id;
        var scheduler = _factory.Services.GetRequiredService<IScheduler>();
        var request = new WorkRequest(Guid.NewGuid(), "llm", "fake-llm", null, WorkPriority.Interactive, await _factory.AccountIdAsync("admin"));
        var lease = await scheduler.AcquireAsync(request, CancellationToken.None);

        Assert.Contains("in use", await RefusalAsync(client, "stop_engine", Args(("instanceId", id))), StringComparison.Ordinal);
        await lease.DisposeAsync();
        var unknown = Guid.NewGuid();
        Assert.Contains(unknown.ToString(), await RefusalAsync(client, "stop_engine", Args(("instanceId", unknown))), StringComparison.Ordinal);
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(Instances() is [{ Leases: 0 }])));
        var stopped = await client.CallToolAsync("stop_engine", Args(("instanceId", id)));

        Assert.Equal(id, stopped.StructuredContent!.Value.GetProperty("instanceId").GetGuid());
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(Instances().Count == 0)));
        await using var scope = _factory.Services.CreateAsyncScope();
        Assert.Single(await scope.ServiceProvider.GetRequiredService<BrainDbContext>().AuditLog.Where(a => a.Action == "scheduler.stop").ToListAsync());
    }
}
