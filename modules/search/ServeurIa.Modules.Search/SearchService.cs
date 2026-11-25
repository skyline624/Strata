using System.Net.Sockets;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Scheduling;
using ServeurIa.Modules.Search.Browser;
using ServeurIa.Modules.Search.Pages;
using ServeurIa.Modules.Search.Providers;

namespace ServeurIa.Modules.Search;

/// <summary>Raw search, single-page reading and the health of the companions: what the HTTP routes and the MCP tools share.</summary>
public sealed class SearchService(ISearchProvider provider, PageService pages, IPageRenderer renderer, IOptions<SearchOptions> options, IScheduler scheduler, IEngineCatalog catalog, TimeProvider time)
{
    private static readonly TimeSpan HealthTtl = TimeSpan.FromSeconds(20);

    private readonly object _lock = new();
    private (SearchHealth Value, DateTimeOffset At)? _health;
    private IReadOnlyList<string> _unresponsive = [];

    public async Task<QueryResponseDto> QueryAsync(QueryBody body, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(body.Query))
        {
            throw new SearchException(400, "The query is required.");
        }

        if (!provider.IsConfigured)
        {
            throw SearchException.Unavailable("Web search is not available: SearXNG is not configured (enable the 'search' profile, see docs/guide/search.md).");
        }

        var categories = new List<string>();
        foreach (var name in body.Categories ?? [])
        {
            categories.Add(SearchCategories.Normalize(name)
                ?? throw new SearchException(400, $"Unknown category '{name}'. Use one of: web, academic, discussions, it, news."));
        }

        if (body.Language is { Length: > 0 } language && language != "all" && language.Length is not (2 or 5))
        {
            throw new SearchException(400, "The language must be 'all' or a code such as 'fr' or 'fr-FR'.");
        }

        SearchResponse response;
        try
        {
            response = await provider.SearchAsync(
                new SearchQuery(body.Query.Trim(), body.Language, categories.Count > 0 ? categories : null, body.TimeRange, body.Page ?? 1, Math.Clamp(body.MaxResults ?? 10, 1, 50)),
                ct);
        }
        catch (ArgumentException e)
        {
            throw new SearchException(400, e.Message);
        }

        lock (_lock)
        {
            _unresponsive = response.UnresponsiveEngines;
        }

        var meta = response.Meta is { } m
            ? new QueryMetaDto(m.NumberOfResults, m.QueryDurationMs, m.Corrections, m.Suggestions)
            : null;
        return new QueryResponseDto([.. response.Results.Select(r => new QueryResultDto(r.Title, r.Url, r.Snippet, r.Engine, r.PublishedDate))], response.UnresponsiveEngines, meta);
    }

    public Task<PageContent> FetchAsync(FetchBody body, string? rateKey, CancellationToken ct)
    {
        if (!Uri.TryCreate(body.Url, UriKind.Absolute, out var url))
        {
            throw new SearchException(400, "The url must be an absolute address (http or https, or .onion through the Tor proxy).");
        }

        if (body.Format is { Length: > 0 } format && format is not ("markdown" or "text"))
        {
            throw new SearchException(400, "The format must be 'markdown' or 'text'.");
        }

        if (OnionBlocklist.IsOnion(url.Host) && options.Value.TorProxy is null)
        {
            throw new SearchException(400, "The .onion address cannot be read: no Tor proxy is configured (set SERVEURIA_SEARCH__TORPROXYURL and start Tor).");
        }

        return FetchAsync(url, body, rateKey, ct);
    }

    public async Task<SearchHealth> HealthAsync(CancellationToken ct)
    {
        var now = time.GetUtcNow();
        var tor = await TorState(ct);
        lock (_lock)
        {
            if (_health is { } cached && now - cached.At < HealthTtl)
            {
                return cached.Value with { RecentUnresponsiveEngines = _unresponsive, Llm = LlmState(), Tor = tor };
            }
        }

        var engines = await provider.HealthAsync(ct);
        var browserConfigured = renderer.IsAvailable;
        var browserUp = browserConfigured && await renderer.PingAsync(ct);
        var torReady = !tor.Configured || tor.Reachable;
        var status = !engines.Configured ? "disabled" : engines.Reachable && (!browserConfigured || browserUp) && torReady ? "ok" : "degraded";
        var health = new SearchHealth(
            status,
            new ProviderStatus(engines.Configured, engines.Reachable, engines.Error, engines.Engines),
            new BrowserStatus(browserConfigured, browserUp, !browserConfigured ? "NotConfigured" : browserUp ? "Ready" : "Unreachable"),
            _unresponsive,
            LlmState(),
            tor);
        lock (_lock)
        {
            _health = (health, now);
        }

        return health;
    }

    /// <summary>
    /// The Tor proxy, when one is configured: a raw connection check on its port. SearXNG sends the engines through it, so a proxy
    /// that answers proves the Tor path is at least there; a circuit is not tested here.
    /// </summary>
    private async Task<TorStatus> TorState(CancellationToken ct)
    {
        if (options.Value.TorProxy is not { } proxy)
        {
            return new TorStatus(false, false, null);
        }

        try
        {
            using var client = new TcpClient();
            await client.ConnectAsync(proxy.Host, proxy.Port is -1 ? 9050 : proxy.Port, ct);
            return new TorStatus(true, true, null);
        }
        catch (Exception e) when (e is SocketException or InvalidOperationException or OperationCanceledException or ArgumentException)
        {
            return new TorStatus(true, false, e.Message);
        }
    }

    public SearchOptions Options => options.Value;

    /// <summary>
    /// The model a research would use: the scheduler picks any LLM engine, so this is the one already running (Ready, then Starting),
    /// else the first installed model (NotLoaded). Read from the scheduler snapshot each time: it is cheap and changes fast.
    /// </summary>
    private LlmStatus LlmState()
    {
        var llm = catalog.All.Where(e => e.Module == "llm" && e.Installed).ToList();
        var ids = llm.Select(e => e.Id).ToHashSet(StringComparer.Ordinal);
        var running = scheduler.Snapshot.Instances.Where(i => ids.Contains(i.EngineId)).ToList();
        foreach (var state in new[] { InstanceState.Ready, InstanceState.Starting })
        {
            if (running.FirstOrDefault(i => i.State == state) is { } instance)
            {
                return new LlmStatus(instance.ModelId ?? FirstModel(llm, instance.EngineId), state.ToString());
            }
        }

        return llm.Count == 0 ? new LlmStatus(null, "Unavailable") : new LlmStatus(FirstModel(llm, llm[0].Id), "NotLoaded");
    }

    private static string? FirstModel(List<EngineManifest> engines, string engineId) =>
        engines.FirstOrDefault(e => e.Id == engineId)?.Models.Select(m => m.Id).FirstOrDefault();

    private async Task<PageContent> FetchAsync(Uri url, FetchBody body, string? rateKey, CancellationToken ct)
    {
        var page = await pages.GetAsync(new PageRequest(url, body.MaxChars ?? 20000, body.Render, RateKey: rateKey), ct);
        return body.Format == "text" ? page with { Markdown = PageCleaner.ToText(page.Markdown) } : page;
    }
}
