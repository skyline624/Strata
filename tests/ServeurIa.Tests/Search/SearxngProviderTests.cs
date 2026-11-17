using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Search.Providers;

namespace ServeurIa.Tests.Search;

/// <summary>The SearXNG JSON client against a fake SearXNG.</summary>
public sealed class SearxngProviderTests : IAsyncLifetime
{
    private FakeWeb _web = null!;

    public async Task InitializeAsync() => _web = await FakeWeb.StartAsync();

    public async Task DisposeAsync() => await _web.DisposeAsync();

    internal static SearxngProvider Provider(string? url)
    {
        var services = new ServiceCollection();
        services.AddHttpClient(SearxngProvider.HttpClientName);
        return new SearxngProvider(services.BuildServiceProvider().GetRequiredService<IHttpClientFactory>(), Options.Create(new SearchOptions { SearxngUrl = url }));
    }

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

    [Fact]
    public async Task MaxResultsCapsTheList()
    {
        FakeSearxng(_web, [.. Enumerable.Range(0, 20).Select(i => new { title = $"t{i}", url = $"https://example.org/{i}", content = "c", engine = "bing", publishedDate = (string?)null, score = 1.0 })]);

        var response = await Provider(_web.Base).SearchAsync(new SearchQuery("q", MaxResults: 5), CancellationToken.None);

        Assert.Equal(5, response.Results.Count);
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
}
