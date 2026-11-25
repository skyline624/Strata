using System.Text.Json;
using Microsoft.AspNetCore.Http;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;

namespace ServeurIa.Tests.Search;

/// <summary>The Search MCP tools through the official client, on the whole brain (FakeEngine as the model).</summary>
public sealed class SearchMcpTests : IAsyncLifetime
{
    private SearchBrain _brain = null!;

    private static async Task<SearchBrain> BrainAsync()
    {
        var brain = await SearchBrain.StartAsync();
        brain.Web.Html("/p/paris", SearchTestKit.Article("Paris", "Paris is the capital of France and its largest city, with about two million inhabitants on the Seine."))
            .Html("/p/lyon", SearchTestKit.Article("Lyon", "Lyon is a large city of France, at the confluence of the Rhone and the Saone rivers."));
        brain.WithResults(("/p/paris", "Paris - Wikipedia", new string('s', 450)), ("/p/lyon", "Lyon", "Lyon is a city."));
        return brain;
    }

    public async Task InitializeAsync() => _brain = await BrainAsync();

    public async Task DisposeAsync() => await _brain.DisposeAsync();

    private async Task<McpClient> ConnectAsync(params string[] scopes)
    {
        var brain = _brain;
        var http = brain.Factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", await brain.KeyAsync(scopes));
        return await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));
    }

    private static JsonElement Structured(CallToolResult result) => result.StructuredContent ?? throw new InvalidOperationException("no structured content: " + string.Concat(result.Content.OfType<TextContentBlock>().Select(t => t.Text)));

    private static Dictionary<string, object?> Args(params (string, object?)[] pairs) => pairs.ToDictionary(p => p.Item1, p => p.Item2);

    private static string ErrorText(CallToolResult result) => string.Concat(result.Content.OfType<TextContentBlock>().Select(t => t.Text));

    [Fact]
    public async Task TheToolsAreListedOnlyForAKeyWithTheSearchScope()
    {
        await using var searcher = await ConnectAsync("mcp", "search");
        await using var other = await ConnectAsync("mcp", "image");

        var tools = (await searcher.ListToolsAsync()).Select(t => t.Name).ToList();

        string[] expected = ["fetch_page", "get_research", "rechercher_web", "research", "web_search"];
        Assert.Equal(expected, expected.Where(tools.Contains).Order());
        Assert.DoesNotContain(await other.ListToolsAsync(), t => expected.Contains(t.Name));
        var research = (await searcher.ListToolsAsync()).Single(t => t.Name == "research");
        Assert.Contains("question", research.JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));
        Assert.Contains("wait_seconds", research.JsonSchema.GetProperty("properties").EnumerateObject().Select(p => p.Name));
        var old = (await searcher.ListToolsAsync()).Single(t => t.Name == "rechercher_web");
        Assert.Equal(["question", "mode", "sources", "consignes"], old.JsonSchema.GetProperty("properties").EnumerateObject().Select(p => p.Name));
    }

    [Fact]
    public async Task WebSearchAndFetchPageAreReadOnlyAndWorkWithoutTheModel()
    {
        await using var client = await ConnectAsync("mcp", "search");
        var brain = _brain;

        var found = Structured(await client.CallToolAsync("web_search", Args(("query", "paris"), ("max_results", 1), ("categories", new[] { "web" }))));
        var page = Structured(await client.CallToolAsync("fetch_page", Args(("url", brain.Web.Base + "/p/lyon"), ("format", "text"))));

        var first = Assert.Single(found.GetProperty("results").EnumerateArray());
        Assert.Equal("Paris - Wikipedia", first.GetProperty("title").GetString());
        Assert.Equal(brain.Web.Base + "/p/paris", first.GetProperty("url").GetString());
        Assert.Equal(JsonValueKind.Null, first.GetProperty("publishedDate").ValueKind);
        Assert.Equal("Lyon", page.GetProperty("title").GetString());
        Assert.Contains("confluence of the Rhone", page.GetProperty("markdown").GetString(), StringComparison.Ordinal);
        Assert.Equal(JsonValueKind.Null, page.GetProperty("author").ValueKind);
        Assert.Equal(JsonValueKind.Null, page.GetProperty("published").ValueKind);
        var tools = await client.ListToolsAsync();
        Assert.True(tools.Single(t => t.Name == "web_search").ProtocolTool.Annotations!.ReadOnlyHint);
        Assert.True(tools.Single(t => t.Name == "fetch_page").ProtocolTool.Annotations!.OpenWorldHint);
    }

    [Fact]
    public async Task WebSearchCarriesSearxngStructuredFeedback()
    {
        var brain = _brain;
        brain.Web.Route("/search", async c =>
        {
            c.Response.ContentType = "application/json";
            await c.Response.WriteAsync("""{"query":"q","number_of_results":42,"query_duration":0.123,"corrections":["capital"],"suggestions":["capital of france","capital de la france"],"results":[{"title":"Paris","url":"https://en.wikipedia.org/wiki/Paris","content":"x","engine":"fake","publishedDate":null,"score":1.0}],"unresponsive_engines":[]}""");
        });
        await using var client = await ConnectAsync("mcp", "search");

        var found = Structured(await client.CallToolAsync("web_search", Args(("query", "paris"))));

        Assert.Equal(42, found.GetProperty("numberOfResults").GetInt32());
        Assert.Equal(123, found.GetProperty("queryDurationMs").GetInt32());
        Assert.Equal("capital", found.GetProperty("corrections").GetString());
        Assert.Equal(["capital of france", "capital de la france"], found.GetProperty("suggestions").EnumerateArray().Select(s => s.GetString()));
    }

    [Fact]
    public async Task ThePrivateNetworkCannotBeReachedThroughFetchPage()
    {
        await using var client = await ConnectAsync("mcp", "search");

        var result = await client.CallToolAsync("fetch_page", Args(("url", "http://169.254.169.254/latest/meta-data/")));

        Assert.True(result.IsError);
        Assert.Contains("public internet", ErrorText(result), StringComparison.Ordinal);
    }

    [Fact]
    public async Task ResearchReturnsTheAnswerWhenItIsQuickAndTheIdWhenItIsNot()
    {
        await using var client = await ConnectAsync("mcp", "search");

        var quick = Structured(await client.CallToolAsync("research", Args(("question", "capital of France"), ("wait_seconds", 60))));
        var detached = Structured(await client.CallToolAsync("research", Args(("question", "capital of France"), ("wait_seconds", 0))));
        var later = Structured(await client.CallToolAsync("get_research", Args(("id", detached.GetProperty("id").GetGuid()), ("wait_seconds", 60))));

        Assert.Equal("Succeeded", quick.GetProperty("state").GetString());
        Assert.Equal(JsonValueKind.Null, quick.GetProperty("error").ValueKind);
        Assert.StartsWith("echo:", quick.GetProperty("answer").GetString(), StringComparison.Ordinal);
        Assert.Equal(2, quick.GetProperty("sources").GetArrayLength());
        Assert.Contains("The answer cites no source.", quick.GetProperty("warnings").EnumerateArray().Select(w => w.GetString()));
        Assert.NotEqual("Succeeded", detached.GetProperty("state").GetString());
        Assert.Equal("Succeeded", later.GetProperty("state").GetString());
        Assert.NotNull(later.GetProperty("answer").GetString());
    }

    [Fact]
    public async Task TheOldNameStillWorksWithItsArgumentsAndItsSourcesAreShort()
    {
        await using var client = await ConnectAsync("mcp", "search");

        var result = Structured(await client.CallToolAsync("rechercher_web", Args(("question", "Quelle est la capitale de la France ?"), ("mode", "speed"), ("sources", new[] { "web" }), ("consignes", "Réponds brièvement"))));

        Assert.StartsWith("echo:", result.GetProperty("answer").GetString(), StringComparison.Ordinal);
        Assert.Contains("<style_instructions>Réponds brièvement</style_instructions>", result.GetProperty("answer").GetString(), StringComparison.Ordinal);
        var sources = result.GetProperty("sources").EnumerateArray().ToList();
        Assert.Equal(2, sources.Count);
        Assert.All(sources, s => Assert.True(s.GetProperty("snippet").GetString()!.Length <= 300));
        Assert.All(sources, s => Assert.StartsWith("http", s.GetProperty("url").GetString(), StringComparison.Ordinal));
        Assert.False(result.TryGetProperty("researchId", out var researchId) && researchId.ValueKind != JsonValueKind.Null);
    }

    [Fact]
    public async Task BadArgumentsAreToolErrorsThatSayWhy()
    {
        await using var client = await ConnectAsync("mcp", "search");

        var mode = await client.CallToolAsync("rechercher_web", Args(("question", "x"), ("mode", "turbo")));
        var source = await client.CallToolAsync("research", Args(("question", "x"), ("sources", new[] { "tv" })));
        var missing = await client.CallToolAsync("get_research", Args(("id", Guid.NewGuid())));
        var category = await client.CallToolAsync("web_search", Args(("query", "x"), ("categories", new[] { "music" })));

        Assert.All(new[] { mode, source, missing, category }, r => Assert.True(r.IsError));
        Assert.Contains("Unknown mode", ErrorText(mode), StringComparison.Ordinal);
        Assert.Contains("Unknown source", ErrorText(source), StringComparison.Ordinal);
        Assert.Contains("Not found", ErrorText(missing), StringComparison.Ordinal);
        Assert.Contains("Unknown category", ErrorText(category), StringComparison.Ordinal);
    }

    [Fact]
    public async Task AnotherAccountCannotReadAResearchByItsId()
    {
        var brain = _brain;
        await using var mine = await ConnectAsync("mcp", "search");
        var started = Structured(await mine.CallToolAsync("research", Args(("question", "capital of France"), ("wait_seconds", 60))));
        await brain.Factory.CreateAccountAsync(await brain.AdminAsync(), "bob");
        using var bobConsole = await brain.Factory.LoginAsync("bob");
        var http = brain.Factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", await brain.Factory.CreateKeyAsync(bobConsole, "mcp", "search"));
        await using var bob = await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));

        var result = await bob.CallToolAsync("get_research", Args(("id", started.GetProperty("id").GetGuid())));

        Assert.True(result.IsError);
        Assert.Contains("Not found", ErrorText(result), StringComparison.Ordinal);
    }
}
