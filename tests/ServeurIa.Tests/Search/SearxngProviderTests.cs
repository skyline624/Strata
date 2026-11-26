using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Infrastructure.Web;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Search.Providers;

namespace ServeurIa.Tests.Search;

/// <summary>The SearXNG JSON client against a fake SearXNG.</summary>
public sealed class SearxngProviderTests : IAsyncLifetime
{
    private FakeWeb _web = null!;

    public async Task InitializeAsync() => _web = await FakeWeb.StartAsync();

    public async Task DisposeAsync() => await _web.DisposeAsync();

    internal static SearxngProvider Provider(string? url, OnionBlocklist? blocklist = null)
    {
        var services = new ServiceCollection();
        services.AddHttpClient(SearxngProvider.HttpClientName);
        return new SearxngProvider(
            services.BuildServiceProvider().GetRequiredService<IHttpClientFactory>(),
            Options.Create(new SearchOptions { SearxngUrl = url }),
            blocklist ?? Blocklist(new SearchOptions { SearxngUrl = url }));
    }

    /// <summary>A blocklist built around the given options (no Tor: disabled) that tests may load by hand.</summary>
    internal static OnionBlocklist Blocklist(SearchOptions options) =>
        new(Options.Create(options), new SafeFetcher(), Microsoft.Extensions.Logging.Abstractions.NullLogger<OnionBlocklist>.Instance);

    /// <summary>A SearXNG that answers <c>/search</c> with <paramref name="results"/> and <c>/config</c> with two engines.</summary>
    internal static void FakeSearxng(FakeWeb web, object[] results, string[][]? unresponsive = null) =>
        web.Route("/search", async c =>
            {
                c.Response.ContentType = "application/json";
                await c.Response.WriteAsync(JsonSerializer.Serialize(new { query = "q", results, unresponsive_engines = unresponsive ?? [] }));
            })
            .Route("/config", async c =>
            {
                c.Response.ContentType = "application/json";
                await c.Response.WriteAsync("""{"engines":[{"name":"bing","enabled":true},{"name":"arxiv","enabled":true},{"name":"qwant","enabled":false}]}""");
            });

    [Fact]
    public async Task ResultsAreMappedAndUnansweringEnginesAreReported()
    {
        FakeSearxng(
            _web,
            [
                new { title = " Paris ", url = "https://en.wikipedia.org/wiki/Paris", content = "Capital of France", engine = "bing", publishedDate = "2026-01-02T00:00:00", score = 2.5 },
                new { title = "Bad", url = "javascript:alert(1)", content = "x", engine = "bing", publishedDate = (string?)null, score = 1.0 },
                new { title = "Relative", url = "/x", content = "x", engine = "bing", publishedDate = (string?)null, score = 1.0 },
                new { title = "Other", url = "https://example.org/", content = "", engine = "arxiv", publishedDate = (string?)null, score = 0.5 },
            ],
            [["duckduckgo", "CAPTCHA"], ["brave"]]);
        var provider = Provider(_web.Base);

        var response = await provider.SearchAsync(new SearchQuery("capital of france"), CancellationToken.None);

        Assert.Equal(["Paris", "Other"], response.Results.Select(r => r.Title));
        Assert.Equal("Capital of France", response.Results[0].Snippet);
        Assert.Equal("bing", response.Results[0].Engine);
        Assert.Equal("2026-01-02T00:00:00", response.Results[0].PublishedDate);
        Assert.Equal(["duckduckgo: CAPTCHA", "brave"], response.UnresponsiveEngines);
    }

    [Fact]
    public async Task TheQueryCarriesLanguageCategoriesTimeRangeAndPage()
    {
        FakeSearxng(_web, []);
        var provider = Provider(_web.Base + "/");

        await provider.SearchAsync(new SearchQuery("café & thé", "fr", ["general", "science"], "month", Page: 2, MaxResults: 3), CancellationToken.None);

        var request = Assert.Single(_web.Requests);
        Assert.StartsWith("/search?format=json&q=caf%C3%A9%20%26%20th%C3%A9&pageno=2&language=fr&categories=general%2Cscience&time_range=month", request, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(5, 5)]
    [InlineData(80, 80)]
    [InlineData(120, 100)]
    public async Task MaxResultsCapsTheList(int requested, int expected)
    {
        FakeSearxng(_web, [.. Enumerable.Range(0, 120).Select(i => new { title = $"t{i}", url = $"https://example.org/{i}", content = "c", engine = "bing", publishedDate = (string?)null, score = 1.0 })]);

        var response = await Provider(_web.Base).SearchAsync(new SearchQuery("q", MaxResults: requested), CancellationToken.None);

        Assert.Equal(expected, response.Results.Count);
    }

    [Fact]
    public async Task AnUnknownTimeRangeIsRefused()
    {
        await Assert.ThrowsAsync<ArgumentException>(() => Provider(_web.Base).SearchAsync(new SearchQuery("q", TimeRange: "decade"), CancellationToken.None));
    }

    [Fact]
    public async Task AForbiddenAnswerSaysToEnableTheJsonFormat()
    {
        _web.Route("/search", c =>
        {
            c.Response.StatusCode = 403;
            return Task.CompletedTask;
        });

        var e = await Assert.ThrowsAsync<SearchProviderException>(() => Provider(_web.Base).SearchAsync(new SearchQuery("q"), CancellationToken.None));

        Assert.Contains("json format", e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AnUnreachableOrBrokenSearxngIsAProviderFailure()
    {
        _web.Route("/search", c => c.Response.WriteAsync("<html>not json</html>"));
        var broken = await Assert.ThrowsAsync<SearchProviderException>(() => Provider(_web.Base).SearchAsync(new SearchQuery("q"), CancellationToken.None));
        var down = await Assert.ThrowsAsync<SearchProviderException>(() => Provider("http://127.0.0.1:1").SearchAsync(new SearchQuery("q"), CancellationToken.None));

        Assert.Contains("could not be reached", broken.Message, StringComparison.Ordinal);
        Assert.Contains("could not be reached", down.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task MetaIsMappedFromTheJsonApiAndMissingFieldsComeOutNull()
    {
        _web.Route("/search", c =>
        {
            c.Response.ContentType = "application/json";
            return c.Response.WriteAsync("""{"query":"q","results":[],"number_of_results":17,"query_duration":0.042,"corrections":["capital"],"suggestions":["capital of france","capital de la france"]}""");
        });

        var response = await Provider(_web.Base).SearchAsync(new SearchQuery("q"), CancellationToken.None);

        Assert.NotNull(response.Meta);
        Assert.Equal(17, response.Meta!.NumberOfResults);
        Assert.Equal(42, response.Meta.QueryDurationMs);
        Assert.Equal("capital", response.Meta.Corrections);
        Assert.Equal(["capital of france", "capital de la france"], response.Meta.Suggestions);
    }

    [Fact]
    public async Task AnAnswerWithoutMetaFieldsLeavesMetaFieldsNullAndKeepsOnionResults()
    {
        _web.Route("/search", c =>
        {
            c.Response.ContentType = "application/json";
            return c.Response.WriteAsync("""{"query":"q","results":[{"title":"Onion","url":"http://abc123def456.onion/page","content":"x","engine":"fake","publishedDate":null,"score":1.0}],"corrections":[],"unresponsive_engines":[]}""");
        });

        var response = await Provider(_web.Base).SearchAsync(new SearchQuery("q"), CancellationToken.None);

        Assert.Null(response.Meta!.NumberOfResults);
        Assert.Null(response.Meta.QueryDurationMs);
        Assert.Null(response.Meta.Corrections);
        Assert.Null(response.Meta.Suggestions);
        Assert.Single(response.Results);
        Assert.Equal("http://abc123def456.onion/page", response.Results[0].Url);
    }

    [Fact]
    public async Task HealthListsTheEnabledEnginesAndReportsAbsenceAndFailure()
    {
        FakeSearxng(_web, []);

        var up = await Provider(_web.Base).HealthAsync(CancellationToken.None);
        var absent = await Provider(null).HealthAsync(CancellationToken.None);
        var down = await Provider("http://127.0.0.1:1").HealthAsync(CancellationToken.None);

        Assert.True(up.Configured && up.Reachable);
        Assert.Equal(["arxiv", "bing"], up.Engines);
        Assert.False(absent.Configured);
        Assert.False(Provider(null).IsConfigured);
        Assert.True(down.Configured);
        Assert.False(down.Reachable);
        Assert.NotNull(down.Error);
        await Assert.ThrowsAsync<SearchProviderException>(() => Provider(null).SearchAsync(new SearchQuery("q"), CancellationToken.None));
    }

    [Theory]
    [InlineData("web", "general")]
    [InlineData("academic", "science")]
    [InlineData("discussions", "social media")]
    [InlineData("IT", "it")]
    [InlineData("news", "news")]
    [InlineData("general", "general")]
    [InlineData("music", null)]
    public void CategoryNamesMapToSearxngOnes(string name, string? expected)
    {
        Assert.Equal(expected, SearchCategories.Normalize(name));
    }

    [Theory]
    [InlineData("onion", "onions")]
    [InlineData("Onions", "onions")]
    public void TheOnionSourceNamesMapToSearxngOnionsCategory(string name, string expected)
    {
        Assert.Equal(expected, SearchCategories.Normalize(name));
    }

    [Fact]
    public async Task AnOnionResultOfABannedHostIsDroppedAndAnAllowedOneStays()
    {
        var blocklist = Blocklist(new SearchOptions { SearxngUrl = _web.Base, TorProxyUrl = "socks5h://127.0.0.1:9050" });
        blocklist.Load([SearchBrain.OnionHash("banned0000.onion")]);
        FakeSearxng(_web,
        [
            new { title = "Banned", url = "http://banned0000.onion/x", content = "x", engine = "fake", publishedDate = (string?)null, score = 2.0 },
            new { title = "Allowed", url = "http://allowed00.onion/x", content = "x", engine = "fake", publishedDate = (string?)null, score = 1.5 },
            new { title = "Web", url = "https://example.org/", content = "x", engine = "fake", publishedDate = (string?)null, score = 1.0 },
        ]);

        var response = await Provider(_web.Base, blocklist).SearchAsync(new SearchQuery("q"), CancellationToken.None);

        Assert.Equal(["Allowed", "Web"], response.Results.Select(r => r.Title));
    }

    [Fact]
    public async Task OnionResultsAreDroppedWhileTheBlocklistIsNotVerified()
    {
        var blocklist = Blocklist(new SearchOptions { TorProxyUrl = "socks5h://127.0.0.1:9050" });
        FakeSearxng(_web,
        [
            new { title = "Onion", url = "http://allowed00.onion/x", content = "x", engine = "fake", publishedDate = (string?)null, score = 1.0 },
            new { title = "Web", url = "https://example.org/", content = "x", engine = "fake", publishedDate = (string?)null, score = 0.5 },
        ]);

        var response = await Provider(_web.Base, blocklist).SearchAsync(new SearchQuery("q"), CancellationToken.None);

        Assert.Equal(["Web"], response.Results.Select(r => r.Title));
    }

    [Fact]
    public void TheBlocklistMatchesTheOnionAddressAhmiaHashes()
    {
        var blocklist = Blocklist(new SearchOptions { TorProxyUrl = "socks5h://127.0.0.1:9050" });
        blocklist.Load([SearchBrain.OnionHash("abcdefghijklmnop.onion")]);

        Assert.True(blocklist.IsBanned("abcdefghijklmnop.onion"));
        Assert.True(blocklist.IsBanned("Abcdefghijklmnop.Onion."));
        Assert.True(blocklist.IsBanned("www.Abcdefghijklmnop.Onion"));
        Assert.False(blocklist.Allows(new Uri("http://docs.abcdefghijklmnop.onion./")));
        Assert.False(blocklist.IsBanned("qqqqqqqqqqqqqqqq.onion"));
        Assert.False(blocklist.IsBanned("https://example.org/"));
    }
}
