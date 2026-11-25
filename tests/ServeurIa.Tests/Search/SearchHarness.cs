using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Infrastructure.Web;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Search.Browser;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Llm;

namespace ServeurIa.Tests.Search;

/// <summary>
/// The whole brain with the real FakeEngine as its LLM, a fake web on loopback that is both the fake SearXNG and the sites it points
/// at, the test address policy (loopback IPv4 allowed), and a fake browser. <see cref="Searxng"/> false leaves SearXNG unconfigured,
/// which is the brain as it ships without the compose profile.
/// </summary>
internal sealed class SearchBrain : IAsyncDisposable
{
    private readonly LlmBrain _llm;
    private HttpClient? _admin;

    private SearchBrain(FakeWeb web, FakeRenderer renderer, LlmBrain llm)
    {
        Web = web;
        Renderer = renderer;
        _llm = llm;
    }

    public FakeWeb Web { get; }

    public FakeRenderer Renderer { get; }

    public BrainFactory Factory => _llm.Factory;

    public static async Task<SearchBrain> StartAsync(bool searxng = true, Func<Uri, string>? render = null, bool useTestPolicy = true, int tokenDelayMs = 0, Action<IServiceCollection>? extra = null)
    {
        var web = await FakeWeb.StartAsync();
        var renderer = new FakeRenderer(render);
        var llm = new LlmBrain(tokenDelayMs, configure: s =>
        {
            s.Configure<SearchOptions>(o => o.PartialAnswerIntervalMs = 100);
            if (searxng)
            {
                s.Configure<SearchOptions>(o => o.SearxngUrl = web.Base);
            }

            if (useTestPolicy)
            {
                s.AddSingleton(FakeWeb.Open);
            }

            s.AddSingleton(FakeWeb.Options());
            s.AddSingleton<IPageRenderer>(renderer);
            extra?.Invoke(s);
            // The mandatory blocklist downloads its hashlist from the fake web whenever a Tor proxy is configured
            // (see OnionBlocklist): a test opts out with an explicit OnionBlocklistUrl (empty: disabled, or an
            // unrouted path: the filter refuses every .onion address until it loads).
            s.Configure<ServeurIa.Modules.Search.SearchOptions>(o => o.OnionBlocklistUrl ??= web.Base + "/blocklist");
        });
        return new SearchBrain(web, renderer, llm);
    }

    /// <summary>The fake SearXNG answers with the given results; each is a page of the same fake web.</summary>
    public SearchBrain WithResults(params (string Path, string Title, string Snippet)[] results)
    {
        SearxngProviderTests.FakeSearxng(Web, [.. results.Select(r => new { title = r.Title, url = Web.Base + r.Path, content = r.Snippet, engine = "fake", publishedDate = (string?)null, score = 1.0 })]);
        return this;
    }

    /// <summary>Serves a fake Ahmia blocklist made of the MD5 hashes of the given .onion addresses (they are banned).</summary>
    public SearchBrain WithBlocklist(params string[] bannedOnions)
    {
        Web.Route("/blocklist", async c =>
        {
            c.Response.ContentType = "text/plain";
            await c.Response.WriteAsync(string.Join('\n', bannedOnions.Select(OnionHash)));
        });
        return this;
    }

    /// <summary>The MD5 of an .onion address, the format of Ahmia's blocklist.</summary>
#pragma warning disable CA5351 // MD5 encrypts nothing here: it copies Ahmia's published hash format.
    public static string OnionHash(string onion) =>
        Convert.ToHexString(System.Security.Cryptography.MD5.HashData(System.Text.Encoding.ASCII.GetBytes(onion))).ToLowerInvariant();
#pragma warning restore CA5351

    public async Task<HttpClient> AdminAsync() => _admin ??= await Factory.AdminAsync();

    /// <summary>A client that signs requests with a new key of the admin account.</summary>
    public async Task<HttpClient> KeyClientAsync(params string[] scopes) => Factory.KeyClient(await Factory.CreateKeyAsync(await AdminAsync(), scopes));

    public async Task<string> KeyAsync(params string[] scopes) => await Factory.CreateKeyAsync(await AdminAsync(), scopes);

    public static async Task<JsonElement> JsonAsync(HttpResponseMessage response, HttpStatusCode expected = HttpStatusCode.OK)
    {
        var text = await response.Content.ReadAsStringAsync();
        Assert.True(response.StatusCode == expected, $"{(int)response.StatusCode}: {text}");
        return text.Length == 0 ? default : JsonDocument.Parse(text).RootElement.Clone();
    }

    public async Task<JsonElement> StartResearchAsync(HttpClient client, object body) =>
        await JsonAsync(await client.PostAsJsonAsync("/api/search/research", body), HttpStatusCode.Accepted);

    public static async Task<JsonElement> WaitResearchAsync(HttpClient client, Guid id, string state = "Succeeded")
    {
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await client.GetFromJsonAsync<JsonElement>($"/api/search/research/{id}");
                    return last.GetProperty("state").GetString() == state;
                },
                seconds: 60),
            $"never reached {state}: {last}");
        return last;
    }

    public IOptions<SearchOptions> Options => Factory.Services.GetRequiredService<IOptions<SearchOptions>>();

    public async ValueTask DisposeAsync()
    {
        _admin?.Dispose();
        _llm.Dispose();
        await Web.DisposeAsync();
    }
}
