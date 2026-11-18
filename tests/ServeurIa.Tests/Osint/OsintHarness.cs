using System.Collections.Concurrent;
using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Osint.Domain;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Osint;

/// <summary>
/// A SpiderFoot 4.0.0 as the brain sees it: the same HTTP endpoints and the same JSON shapes (<c>/startscan</c>, <c>/scanstatus</c>,
/// <c>/scaneventresults</c>, <c>/stopscan</c>, <c>/scandelete</c>, and the <c>modules-meta.json</c> the image serves). A scan stays RUNNING
/// until the test calls <see cref="Finish"/>.
/// </summary>
internal sealed class FakeSpiderFoot : HttpMessageHandler
{
    private const string Meta = """
        [
          {"name":"sfp_dnsresolve","descr":"Resolve names","groups":["footprint","investigate","passive"],"flags":[],"cats":["DNS"]},
          {"name":"sfp_crt","descr":"Certificate transparency","groups":["footprint","investigate","passive"],"flags":[],"cats":["Search Engines"]},
          {"name":"sfp_accounts","descr":"Usernames on sites","groups":["footprint","passive"],"flags":["slow"],"cats":["Social Media"]},
          {"name":"sfp_shodan","descr":"Shodan","groups":["footprint","investigate","passive"],"flags":["apikey"],"cats":["Search Engines"]},
          {"name":"sfp_portscan_tcp","descr":"Port scan","groups":["footprint","investigate"],"flags":["slow","invasive"],"cats":["Crawling and Scanning"]},
          {"name":"sfp_tool_nmap","descr":"Nmap","groups":["footprint"],"flags":["tool","slow","invasive"],"cats":["Crawling and Scanning"]}
        ]
        """;

    private readonly ConcurrentDictionary<string, string> _status = new();

    private readonly ConcurrentDictionary<string, JsonElement[]> _events = new();

    private int _counter;

    public ConcurrentQueue<(string Id, string Target, string[] Modules)> Started { get; } = new();

    public ConcurrentQueue<string> Stopped { get; } = new();

    public ConcurrentQueue<string> Deleted { get; } = new();

    public bool Down { get; set; }

    public string LastId => Started.Last().Id;

    /// <summary>The scan is over; <paramref name="rows"/> are its events, each <c>[seen, data, source, module, confidence, visibility, risk, hash, fp, parentFp, type]</c>.</summary>
    public void Finish(string id, string status = "FINISHED", params object[][] rows)
    {
        _events[id] = [.. rows.Select(r => JsonSerializer.SerializeToElement(r))];
        _status[id] = status;
    }

    public static object[] Row(string type, string data, string module = "sfp_dnsresolve", string source = "example.org", int risk = 0) =>
        ["2026-11-17 10:00:00", data, source, module, 100, 1, risk, Guid.NewGuid().ToString("N"), 0, 0, type];

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        if (Down)
        {
            throw new HttpRequestException("connection refused");
        }

        var path = request.RequestUri!.AbsolutePath;
        var query = System.Web.HttpUtility.ParseQueryString(request.RequestUri.Query);
        string json;
        switch (path)
        {
            case "/static/modules-meta.json":
                json = Meta;
                break;
            case "/startscan":
                var form = System.Web.HttpUtility.ParseQueryString(request.Content!.ReadAsStringAsync(cancellationToken).Result);
                Assert.Equal("", form["typelist"]);
                Assert.Equal("", form["usecase"]);
                var id = "sf" + Interlocked.Increment(ref _counter);
                Started.Enqueue((id, form["scantarget"]!, form["modulelist"]!.Split(',')));
                _status[id] = "RUNNING";
                json = JsonSerializer.Serialize(new[] { "SUCCESS", id });
                break;
            case "/scanstatus":
                json = _status.TryGetValue(query["id"]!, out var status)
                    ? JsonSerializer.Serialize(new object[] { query["id"]!, "t", "2026-11-17 10:00:00", "2026-11-17 10:00:01", "0", status, new { HIGH = 0 } })
                    : "[]";
                break;
            case "/scaneventresults":
                json = JsonSerializer.Serialize(_events.GetValueOrDefault(query["id"]!) ?? []);
                break;
            case "/stopscan":
                Stopped.Enqueue(query["id"]!);
                _status[query["id"]!] = "ABORT-REQUESTED";
                json = "\"\"";
                break;
            case "/scandelete":
                Deleted.Enqueue(query["id"]!);
                _status.TryRemove(query["id"]!, out _);
                json = "\"\"";
                break;
            default:
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        }

        return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, Encoding.UTF8, "application/json") });
    }
}

internal sealed class FakeResolver : IOsintResolver
{
    public Dictionary<string, IPAddress[]> Answers { get; } = [];

    public Task<IReadOnlyList<IPAddress>> ResolveAsync(string host, CancellationToken ct) =>
        Task.FromResult<IReadOnlyList<IPAddress>>(Answers.GetValueOrDefault(host) ?? []);
}

/// <summary>The whole brain with the fake SpiderFoot behind the module, polled every 50 ms.</summary>
internal sealed class OsintBrain : IDisposable
{
    public OsintBrain()
    {
        Factory = new BrainFactory(
            configure: s =>
            {
                s.AddHttpClient(SpiderFootClient.HttpClientName).ConfigurePrimaryHttpMessageHandler(() => SpiderFoot);
                s.AddSingleton<IOsintResolver>(Resolver);
            },
            settings: new Dictionary<string, string?> { ["Osint:SpiderFootUrl"] = "http://spiderfoot.test:5001", ["Osint:PollMilliseconds"] = "50" });
    }

    public BrainFactory Factory { get; }

    public FakeSpiderFoot SpiderFoot { get; } = new();

    public FakeResolver Resolver { get; } = new();

    public OsintService Service => Factory.Services.GetRequiredService<OsintService>();

    public void Dispose() => Factory.Dispose();

    /// <summary>An admin console client; the module is turned on and roomy limits are set unless <paramref name="enable"/> is false.</summary>
    public async Task<HttpClient> AdminAsync(bool enable = true)
    {
        var admin = await Factory.AdminAsync();
        if (enable)
        {
            await SetAsync(admin, new { enabled = true, scansPerDay = 100, maxConcurrentScans = 10 });
        }

        return admin;
    }

    public static async Task SetAsync(HttpClient admin, object settings) =>
        (await admin.PutAsJsonAsync("/api/osint/settings", settings)).EnsureSuccessStatusCode();

    public static Dictionary<string, object?> Body(string target = "example.org", string kind = "domain", string purpose = "Check the exposure of my own domain", (string Key, object? Value)[]? extra = null) =>
        new Dictionary<string, object?> { ["target"] = target, ["kind"] = kind, ["purpose"] = purpose }.Concat((extra ?? []).Select(m => KeyValuePair.Create(m.Key, m.Value))).ToDictionary();

    public static async Task<JsonElement> StartAsync(HttpClient client, object body, HttpStatusCode expected = HttpStatusCode.Accepted)
    {
        var response = await client.PostAsJsonAsync("/api/osint/scans", body);
        Assert.Equal(expected, response.StatusCode);
        return await BrainFactory.Json(response);
    }

    public static async Task<JsonElement> WaitAsync(HttpClient client, Guid id, string state)
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await client.GetFromJsonAsync<JsonElement>($"/api/osint/scans/{id}");
                    return last.GetProperty("state").GetString() == state;
                },
                seconds: 20),
            $"never reached {state}: {last}");
        return last;
    }

    public async Task<JsonElement[]> AuditAsync(HttpClient admin, string? action = null) =>
        [.. (await admin.GetFromJsonAsync<JsonElement>("/api/osint/audit?limit=1000" + (action is null ? "" : "&action=" + action))).EnumerateArray()];

    public async Task SqlAsync(Func<BrainDbContext, Task> action)
    {
        await using var scope = Factory.Services.CreateAsyncScope();
        await action(scope.ServiceProvider.GetRequiredService<BrainDbContext>());
    }

    public Task AgeAsync(Guid scanId, DateTimeOffset endedAt) =>
        SqlAsync(db => db.Set<OsintScan>().IgnoreQueryFilters().Where(s => s.Id == scanId).ExecuteUpdateAsync(u => u.SetProperty(s => s.EndedAt, (DateTimeOffset?)endedAt)));
}
