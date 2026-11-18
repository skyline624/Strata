namespace ServeurIa.Modules.Search;

/// <summary>
/// The <c>Search</c> section of the configuration (env <c>SERVEURIA_SEARCH__SEARXNGURL</c>...). The compose profile <c>search</c> and
/// <c>deploy/install.sh --search</c> fill it; without it the module answers but reports itself degraded.
/// </summary>
public sealed class SearchOptions
{
    public bool NativeWorkers { get; set; }
    /// <summary>Base URL of the SearXNG companion (<c>http://searxng:8080</c>). Empty: no web search.</summary>
    public string? SearxngUrl { get; set; }

    /// <summary>WebSocket URL of the Playwright companion (<c>ws://playwright:3000/</c>). Empty: no JavaScript rendering.</summary>
    public string? BrowserUrl { get; set; }

    /// <summary>The port the brain's filtering proxy listens on, the only way out of the browser.</summary>
    public int BrowserProxyPort { get; set; } = 3128;

    /// <summary>How the browser container reaches that proxy (<c>http://serveur-ia:3128</c>); default <c>http://serveur-ia:{port}</c>.</summary>
    public string? BrowserProxyUrl { get; set; }

    /// <summary>How long the <c>rechercher_web</c> alias waits for the answer before it hands back the research id.</summary>
    public int AliasWaitSeconds { get; set; } = 300;

    /// <summary>The partial answer of a research is saved at most this often while it is written (milliseconds).</summary>
    public int PartialAnswerIntervalMs { get; set; } = 1000;

    public bool HasSearxng => Uri.TryCreate(SearxngUrl, UriKind.Absolute, out _);

    public bool HasBrowser => !string.IsNullOrWhiteSpace(BrowserUrl);
}
