using System.ClientModel;
using System.ClientModel.Primitives;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Anthropic;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using OpenAI;
using OpenAI.Chat;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Llm;

/// <summary>The whole brain on a simulated host, with the real FakeEngine as its only LLM engine.</summary>
internal sealed class LlmBrain : IDisposable
{
    private readonly string _enginesDir;

    public LlmBrain(int tokenDelayMs = 0, Action<IServiceCollection>? configure = null, string engineId = "fake-engine")
    {
        // The manifest points at the built FakeEngine, so each test can set the engine's environment.
        _enginesDir = Directory.CreateTempSubdirectory("sia-llm-engines-").FullName;
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        Directory.CreateDirectory(Path.Combine(_enginesDir, "fake"));
        File.WriteAllText(
            Path.Combine(_enginesDir, "fake", "engine.yaml"),
            $$"""
            id: {{engineId}}
            module: llm
            version: 0.1.0
            runtime:
              kind: dotnet
              command: ["dotnet", "{{bin}}/ServeurIa.FakeEngine.dll", "--socket", "{socket}"]
              workingDir: "{{bin}}"
              env:
                FAKE_ENGINE_TOKEN_DELAY_MS: "{{tokenDelayMs}}"
            requirements:
              gpus: { min: 0, max: 1 }
              vramMibPerGpu: 0
              hostRamMib: 256
              startupTimeoutSeconds: 30
            profiles:
              normal: { args: [] }
            models: []
            """);
        Factory = new BrainFactory(
            enginesDir: _enginesDir,
            configure: s =>
            {
                s.AddSingleton<IHostProbe>(new FakeHostProbe(2));
                configure?.Invoke(s);
            });
    }

    public BrainFactory Factory { get; }

    public IScheduler Scheduler => Factory.Services.GetRequiredService<IScheduler>();

    /// <summary>Signs in as the first admin and creates an API key with <paramref name="scopes"/>.</summary>
    public async Task<string> KeyAsync(params string[] scopes)
    {
        using var admin = await Factory.AdminAsync();
        return await Factory.CreateKeyAsync(admin, scopes);
    }

    public HttpClient Http(string? bearer = null, string? apiKeyHeader = null)
    {
        var client = Factory.CreateClient(new WebApplicationFactoryClientOptions { HandleCookies = false, AllowAutoRedirect = false });
        client.Timeout = TimeSpan.FromSeconds(60);
        if (bearer is not null)
        {
            client.DefaultRequestHeaders.Authorization = new("Bearer", bearer);
        }

        if (apiKeyHeader is not null)
        {
            client.DefaultRequestHeaders.Add("x-api-key", apiKeyHeader);
        }

        return client;
    }

    public ChatClient OpenAiChat(string key, string model = "fake-llm") => new(
        model,
        new ApiKeyCredential(key),
        new OpenAIClientOptions
        {
            Endpoint = new Uri("http://localhost/v1"),
            Transport = new HttpClientPipelineTransport(Http()),
            RetryPolicy = new ClientRetryPolicy(0),
        });

    public AnthropicClient AnthropicApi(string key) => new()
    {
        ApiKey = key,
        BaseUrl = "http://localhost",
        HttpClient = Http(),
        MaxRetries = 0,
    };

    /// <summary>Raw JSON call, for what the SDKs hide (reasoning_content, error envelopes, the exact SSE frames).</summary>
    public static Task<HttpResponseMessage> PostAsync(HttpClient client, string path, object body, bool stream = false) =>
        client.SendAsync(
            new HttpRequestMessage(HttpMethod.Post, path) { Content = JsonContent.Create(body) },
            stream ? HttpCompletionOption.ResponseHeadersRead : HttpCompletionOption.ResponseContentRead);

    /// <summary>The <c>data:</c> payloads of an SSE body, in order.</summary>
    public static async Task<List<string>> DataFramesAsync(HttpResponseMessage response)
    {
        var frames = new List<string>();
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(), Encoding.UTF8);
        while (await reader.ReadLineAsync() is { } line)
        {
            if (line.StartsWith("data: ", StringComparison.Ordinal))
            {
                frames.Add(line[6..]);
            }
        }

        return frames;
    }

    /// <summary>Waits until the engine has no lease on it (the stream ended or the caller left).</summary>
    public async Task<bool> WaitUntilLeasesAreFreeAsync() =>
        await BrainFactory.WaitUntil(() => Task.FromResult(
            Scheduler.Snapshot.Instances.Count > 0 && Scheduler.Snapshot.Instances.All(i => i.Leases == 0)));

    public void Dispose()
    {
        Factory.Dispose();
        try
        {
            Directory.Delete(_enginesDir, recursive: true);
        }
        catch (IOException)
        {
            // Best effort.
        }
    }

    public static JsonElement Parse(string json) => JsonDocument.Parse(json).RootElement.Clone();
}
