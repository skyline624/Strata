namespace ServeurIa.Modules.Search.Providers;

/// <summary>
/// What to look for. <see cref="Categories"/> are SearXNG's: <c>general</c>, <c>science</c>, <c>it</c>, <c>news</c>, <c>social media</c>
/// (<see cref="SearchCategories.Normalize"/> also accepts the names the API and MCP tools use: <c>web</c>, <c>academic</c>, <c>discussions</c>).
/// </summary>
public sealed record SearchQuery(
    string Text,
    string? Language = null,
    IReadOnlyList<string>? Categories = null,
    string? TimeRange = null,
    int Page = 1,
    int MaxResults = 10);

public sealed record SearchResult(string Title, string Url, string Snippet, string? Engine, string? PublishedDate, double Score);

public sealed record SearchResponse(IReadOnlyList<SearchResult> Results, IReadOnlyList<string> UnresponsiveEngines);

public sealed record ProviderHealth(bool Configured, bool Reachable, string? Error, IReadOnlyList<string> Engines);

public sealed class SearchProviderException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>A source of web search results. V1 has one, SearXNG; an API provider (Brave...) may be added behind this.</summary>
public interface ISearchProvider
{
    string Name { get; }

    /// <summary>False when no address is configured: the module then reports itself degraded.</summary>
    bool IsConfigured { get; }

    /// <exception cref="SearchProviderException">The provider is unreachable or answered badly.</exception>
    Task<SearchResponse> SearchAsync(SearchQuery query, CancellationToken ct);

    Task<ProviderHealth> HealthAsync(CancellationToken ct);
}

public static class SearchCategories
{
    public static readonly IReadOnlyList<string> Known = ["general", "science", "it", "news", "social media"];

    /// <summary>The SearXNG category of a name; null when unknown.</summary>
    public static string? Normalize(string name) => name.Trim().ToLowerInvariant() switch
    {
        "web" or "general" => "general",
        "academic" or "science" => "science",
        "discussions" or "social media" or "social" => "social media",
        "it" => "it",
        "news" => "news",
        _ => null,
    };
}
