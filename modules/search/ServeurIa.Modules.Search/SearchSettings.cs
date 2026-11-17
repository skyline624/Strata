using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Web;

namespace ServeurIa.Modules.Search;

/// <summary>What an administrator can change (<c>PUT /api/search/settings</c>).</summary>
public sealed record SearchSettings
{
    /// <summary>Respect the robots.txt of the sites the agent reads (default). A page given to <c>fetch_page</c> follows the same rule.</summary>
    public bool RespectRobots { get; init; } = true;

    /// <summary>Page and search requests one key (account) may make per minute.</summary>
    public int RequestsPerMinute { get; init; } = 120;

    /// <summary>Pause between two requests to one site, in milliseconds.</summary>
    public int HostIntervalMs { get; init; } = 1000;

    /// <summary>Days a research is kept; 0 keeps them until they are deleted.</summary>
    public int RetentionDays { get; init; } = 90;

    /// <summary>Use the JavaScript browser when it is installed.</summary>
    public bool BrowserEnabled { get; init; } = true;
}

/// <summary>Loads and saves <see cref="SearchSettings"/> and applies the limits to the shared fetcher.</summary>
public sealed class SearchSettingsService(ISettingsStore store, SafeFetcherOptions fetcher)
{
    public const string Key = "search.settings";

    private SearchSettings? _cached;

    public async Task<SearchSettings> GetAsync(CancellationToken ct)
    {
        if (_cached is null)
        {
            _cached = await store.GetAsync<SearchSettings>(Key, ct) ?? new SearchSettings();
            Apply(_cached);
        }

        return _cached;
    }

    public async Task<SearchSettings> SetAsync(SearchSettings settings, CancellationToken ct)
    {
        if (settings.RequestsPerMinute is < 1 or > 6000)
        {
            throw new SearchException(400, "'requestsPerMinute' must be between 1 and 6000.");
        }

        if (settings.HostIntervalMs is < 0 or > 60_000)
        {
            throw new SearchException(400, "'hostIntervalMs' must be between 0 and 60000.");
        }

        if (settings.RetentionDays is < 0 or > 3650)
        {
            throw new SearchException(400, "'retentionDays' must be between 0 and 3650.");
        }

        await store.SetAsync(Key, settings, ct);
        _cached = settings;
        Apply(settings);
        return settings;
    }

    private void Apply(SearchSettings settings)
    {
        fetcher.KeyRequestsPerMinute = settings.RequestsPerMinute;
        fetcher.HostMinInterval = TimeSpan.FromMilliseconds(settings.HostIntervalMs);
    }
}
