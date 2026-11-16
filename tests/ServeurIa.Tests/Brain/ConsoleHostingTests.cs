using System.Net;

namespace ServeurIa.Tests.Brain;

public sealed class ConsoleHostingTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("sia-web-").FullName;

    public ConsoleHostingTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, "assets"));
        File.WriteAllText(Path.Combine(_root, "index.html"), "<html>console</html>");
        File.WriteAllText(Path.Combine(_root, "assets", "app-abc123.js"), "console.log(1)");
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private BrainFactory Factory(string? webRoot = null) =>
        new(settings: new Dictionary<string, string?> { ["WebRoot"] = webRoot ?? _root });

    [Fact]
    public async Task ServesTheConsoleFilesAndFallsBackToIndexForClientRoutes()
    {
        using var factory = Factory();
        using var client = factory.NewClient();

        var root = await client.GetAsync("/");
        var route = await client.GetAsync("/models/import");
        var asset = await client.GetAsync("/assets/app-abc123.js");

        Assert.Equal("<html>console</html>", await root.Content.ReadAsStringAsync());
        Assert.Equal("<html>console</html>", await route.Content.ReadAsStringAsync());
        Assert.Equal("text/html", route.Content.Headers.ContentType?.MediaType);
        Assert.Equal("no-cache", route.Headers.CacheControl?.ToString());
        Assert.Equal("console.log(1)", await asset.Content.ReadAsStringAsync());
        Assert.Contains("immutable", asset.Headers.CacheControl?.ToString(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task TheApiKeepsItsOwnNotFoundAndMissingFilesAreNotIndex()
    {
        using var factory = Factory();
        using var client = factory.NewClient();

        foreach (var path in new[] { "/api/nope", "/v1/nope", "/mcp/nope", "/openapi/nope", "/assets/missing.js", "/robots.txt" })
        {
            var response = await client.GetAsync(path);
            Assert.True(response.StatusCode is HttpStatusCode.NotFound or HttpStatusCode.Unauthorized, $"{path} -> {response.StatusCode}");
            Assert.DoesNotContain("console</html>", await response.Content.ReadAsStringAsync(), StringComparison.Ordinal);
        }

        Assert.Equal(HttpStatusCode.OK, (await client.GetAsync("/health")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await client.PostAsync("/models", null)).StatusCode);
    }

    [Fact]
    public async Task WithoutAConsoleBuildNothingIsServed()
    {
        using var factory = Factory(Path.Combine(_root, "absent"));
        using var client = factory.NewClient();

        Assert.Equal(HttpStatusCode.NotFound, (await client.GetAsync("/")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await client.GetAsync("/models")).StatusCode);
    }
}
