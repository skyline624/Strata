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

    /// <summary>
    /// SOCKS5 address reachable by both the search worker and the brain. Empty: no Tor.
    /// The installer writes it to the SearXNG settings and the brain reports the proxy in <c>GET /api/search/health</c> and can
    /// fetch <c>.onion</c> URLs through it.
    /// </summary>
    public string? TorProxyUrl { get; set; }

    /// <summary>
    /// Where the mandatory blocklist of .onion addresses is downloaded from when Tor is configured (see
    /// <see cref="OnionBlocklist"/>). Unset: Ahmia's public hashlist. Empty string: the filter is disabled.
    /// </summary>
    public string? OnionBlocklistUrl { get; set; }

    public bool HasSearxng => Uri.TryCreate(SearxngUrl, UriKind.Absolute, out _);

    public bool HasBrowser => !string.IsNullOrWhiteSpace(BrowserUrl);

    /// <summary>True when a Tor proxy is configured, whatever the shape of the address.</summary>
    public bool HasTor => Uri.TryCreate(TorProxyUrl, UriKind.Absolute, out _);

    /// <summary>The Tor proxy as an address with a port; port falls back to Tor's SOCKS5 default.</summary>
    public Uri? TorProxy => Uri.TryCreate(TorProxyUrl, UriKind.Absolute, out var proxy) && proxy.Host.Length > 0 ? proxy : null;
}
