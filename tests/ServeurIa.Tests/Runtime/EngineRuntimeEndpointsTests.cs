using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using ServeurIa.Brain.Endpoints;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Models;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Settings;

namespace ServeurIa.Tests.Runtime;

/// <summary>The admin endpoints on a small app of their own (no Program, no authorization).</summary>
public sealed class EngineRuntimeEndpointsTests : IAsyncLifetime
{
    private WebApplication _app = null!;
    private HttpClient _client = null!;

    public async Task InitializeAsync()
    {
        var builder = WebApplication.CreateBuilder();
        builder.WebHost.UseTestServer();
        builder.Logging.ClearProviders();
        builder.Services.AddSingleton<IHostProbe>(new FakeHostProbe(2));
        builder.Services.AddSingleton<ISettingsStore, InMemorySettingsStore>();
        builder.Services.AddSingleton<IEngineCatalog>(new ListCatalog(TestKit.FakeManifest(gpuMin: 1, vramMibPerGpu: 1000)));
        builder.Services.AddSingleton<IModelStore>(new StubModels());
        builder.Services.AddEngineRuntime(builder.Configuration);
        _app = builder.Build();
        _app.MapEngineRuntimeEndpoints(authorize: false);
        await _app.StartAsync();
        _client = _app.GetTestClient();
    }

    public async Task DisposeAsync()
    {
        _client.Dispose();
        await _app.DisposeAsync();
    }

    private async Task<string?> ActiveProfileAsync() =>
        (await _client.GetFromJsonAsync<JsonElement>("/api/profiles")).EnumerateArray()
            .Single(p => p.GetProperty("active").GetBoolean()).GetProperty("name").GetString();

    private static StringContent Json(string json) => new(json, Encoding.UTF8, "application/json");

    private const string GameProfile = """{"name":"game","engineArgsProfile":"game","allowedEngines":{"any":["*"],"1":[]}}""";

    [Fact]
    public async Task HostReportsTheCards()
    {
        var host = await _client.GetFromJsonAsync<JsonElement>("/api/host");

        Assert.Equal(2, host.GetProperty("gpus").GetArrayLength());
        Assert.Equal("NVIDIA GeForce RTX 3090", host.GetProperty("gpus")[0].GetProperty("name").GetString());
        Assert.Equal(24576, host.GetProperty("gpus")[1].GetProperty("vramTotalMib").GetInt32());
    }

    [Fact]
    public async Task EnginesListsTheCatalogAndItsProblems()
    {
        var engines = await _client.GetFromJsonAsync<JsonElement>("/api/engines");

        Assert.Equal("fake-engine", engines[0].GetProperty("id").GetString());
        Assert.Equal("llm", engines[0].GetProperty("module").GetString());
        Assert.Equal(1, engines[0].GetProperty("requirements").GetProperty("gpus").GetProperty("min").GetInt32());
        Assert.Equal(0, (await _client.GetFromJsonAsync<JsonElement>("/api/engines/problems")).GetArrayLength());
    }

    [Fact]
    public async Task SchedulerReportsTheActiveProfileAndTheCards()
    {
        JsonElement scheduler = default;
        for (var i = 0; i < 100 && scheduler.ValueKind != JsonValueKind.Object || scheduler.GetProperty("gpus").GetArrayLength() == 0; i++)
        {
            await Task.Delay(50);
            scheduler = await _client.GetFromJsonAsync<JsonElement>("/api/scheduler");
        }

        Assert.Equal("normal", scheduler.GetProperty("activeProfile").GetString());
        Assert.Equal(2, scheduler.GetProperty("gpus").GetArrayLength());
        Assert.Equal(0, scheduler.GetProperty("queue").GetArrayLength());
    }

    [Fact]
    public async Task SchedulerEventsStreamSnapshotsAsServerSentEvents()
    {
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(20));
        using var response = await _client.GetAsync("/api/scheduler/events", HttpCompletionOption.ResponseHeadersRead, cts.Token);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(cts.Token));

        var lines = new List<string>();
        while (!lines.Any(l => l.StartsWith("data:", StringComparison.Ordinal)))
        {
            lines.Add((await reader.ReadLineAsync(cts.Token))!);
        }

        var data = lines.First(l => l.StartsWith("data:", StringComparison.Ordinal))["data:".Length..];
        Assert.True(JsonDocument.Parse(data).RootElement.TryGetProperty("activeProfile", out _));
    }

    [Fact]
    public async Task ProfilesCanBeCreatedActivatedAndDeleted()
    {
        var list = await _client.GetFromJsonAsync<JsonElement>("/api/profiles");
        Assert.Equal(1, list.GetArrayLength());
        Assert.Equal("normal", list[0].GetProperty("name").GetString());
        Assert.True(list[0].GetProperty("active").GetBoolean());
        Assert.Equal("*", list[0].GetProperty("allowedEngines").GetProperty("any")[0].GetString());

        // No allowedEngines in the body (what the console sends): every engine on every card.
        Assert.Equal(HttpStatusCode.Created, (await _client.PostAsync("/api/profiles", Json("""{"name":"plain","engineArgsProfile":"plain"}"""))).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await _client.DeleteAsync("/api/profiles/plain")).StatusCode);

        Assert.Equal(HttpStatusCode.Created, (await _client.PostAsync("/api/profiles", Json(GameProfile))).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await _client.PostAsync("/api/profiles", Json(GameProfile))).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await _client.PostAsync("/api/profiles", Json("""{"name":"Bad Name","engineArgsProfile":"x","allowedEngines":{}}"""))).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await _client.PutAsync("/api/profiles/other", Json(GameProfile))).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _client.PutAsync("/api/profiles/ghost", Json(GameProfile.Replace("game", "ghost", StringComparison.Ordinal)))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await _client.PutAsync("/api/profiles/game", Json(GameProfile))).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await _client.GetAsync("/api/profiles/game")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _client.GetAsync("/api/profiles/ghost")).StatusCode);

        Assert.Equal(HttpStatusCode.OK, (await _client.PostAsync("/api/profiles/game/activate", null)).StatusCode);
        Assert.Equal("game", await ActiveProfileAsync());
        Assert.Equal(HttpStatusCode.Conflict, (await _client.DeleteAsync("/api/profiles/game")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _client.PostAsync("/api/profiles/ghost/activate", null)).StatusCode);

        Assert.Equal(HttpStatusCode.OK, (await _client.PostAsync("/api/profiles/normal/activate", null)).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await _client.DeleteAsync("/api/profiles/game")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await _client.DeleteAsync("/api/profiles/game")).StatusCode);
    }

    [Fact]
    public async Task ModulesListTheAvailableOnesAndKeepTheEnabledSet()
    {
        var before = await _client.GetFromJsonAsync<JsonElement>("/api/modules");
        Assert.Equal("llm", before[0].GetProperty("id").GetString());
        Assert.True(before[0].GetProperty("enabled").GetBoolean()); // never configured: all enabled

        var put = await _client.PutAsync("/api/modules", Json("""{"enabled":[]}"""));

        Assert.Equal(HttpStatusCode.OK, put.StatusCode);
        Assert.False((await put.Content.ReadFromJsonAsync<JsonElement>())[0].GetProperty("enabled").GetBoolean());
        Assert.False((await _client.GetFromJsonAsync<JsonElement>("/api/modules"))[0].GetProperty("enabled").GetBoolean());
        Assert.Equal(HttpStatusCode.BadRequest, (await _client.PutAsync("/api/modules", Json("""{"enabled":[" "]}"""))).StatusCode);
    }

    [Fact]
    public async Task SelftestChecksThatAnEngineOfTheModuleIsUsable()
    {
        var ok = await _client.PostAsync("/api/modules/llm/selftest", null);
        Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
        Assert.True((await ok.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("ok").GetBoolean());

        Assert.Equal(HttpStatusCode.NotFound, (await _client.PostAsync("/api/modules/nope/selftest", null)).StatusCode);
    }

    [Fact]
    public async Task ConfigurationExportsAndImportsToTheSameYaml()
    {
        await _client.PostAsync("/api/profiles", Json(GameProfile));
        await _client.PutAsync("/api/modules", Json("""{"enabled":["llm"]}"""));
        await _client.PostAsync("/api/profiles/game/activate", null);
        var exported = await _client.GetAsync("/api/config/export");
        var yaml = await exported.Content.ReadAsStringAsync();
        Assert.Equal("application/yaml", exported.Content.Headers.ContentType?.MediaType);

        // Wreck the configuration, then restore it from the export.
        await _client.PostAsync("/api/profiles/normal/activate", null);
        await _client.DeleteAsync("/api/profiles/game");
        await _client.PutAsync("/api/modules", Json("""{"enabled":[]}"""));
        var imported = await _client.PostAsync("/api/config/import", new StringContent(yaml, Encoding.UTF8, "application/yaml"));

        Assert.Equal(HttpStatusCode.NoContent, imported.StatusCode);
        Assert.Equal(yaml, await _client.GetStringAsync("/api/config/export"));
        Assert.Equal("game", await ActiveProfileAsync());
    }

    [Fact]
    public async Task AnInvalidConfigurationImportIsRefused()
    {
        var before = await _client.GetStringAsync("/api/config/export");

        var response = await _client.PostAsync("/api/config/import", new StringContent("profiles: []", Encoding.UTF8, "application/yaml"));

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal(before, await _client.GetStringAsync("/api/config/export"));
    }
}
