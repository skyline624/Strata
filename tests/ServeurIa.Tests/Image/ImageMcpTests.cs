using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Image;

/// <summary>The two Image MCP tools through the official client, on the real scheduler and the FakeEngine.</summary>
public sealed class ImageMcpTests : IDisposable
{
    private readonly ImageBrain _brain = new();

    private HttpClient? _admin;

    public void Dispose()
    {
        _admin?.Dispose();
        _brain.Dispose();
    }

    private async Task<McpClient> ConnectAsync(string key)
    {
        var http = _brain.Factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", key);
        return await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));
    }

    private async Task<string> KeyAsync(params string[] scopes)
    {
        _admin ??= await _brain.Factory.AdminAsync();
        return await _brain.Factory.CreateKeyAsync(_admin, scopes);
    }

    private static JsonElement Structured(CallToolResult result) => result.StructuredContent ?? throw new InvalidOperationException("no structured content");

    private static Dictionary<string, object?> Args(params (string, object?)[] pairs) => pairs.ToDictionary(p => p.Item1, p => p.Item2);

    [Fact]
    public async Task TheToolsAreListedOnlyForAKeyWithTheImageScope()
    {
        await using var painter = await ConnectAsync(await KeyAsync("mcp", "image"));
        await using var video = await ConnectAsync(await KeyAsync("mcp", "video"));

        var listed = await painter.ListToolsAsync();

        Assert.Equal(["image_generate", "image_list_generations"], listed.Select(t => t.Name).Where(n => n.StartsWith("image_", StringComparison.Ordinal)).Order());
        Assert.DoesNotContain(await painter.ListToolsAsync(), t => t.Name.StartsWith("video_", StringComparison.Ordinal));
        Assert.DoesNotContain(await video.ListToolsAsync(), t => t.Name.StartsWith("image_", StringComparison.Ordinal));
        Assert.Contains("prompt", listed.Single(t => t.Name == "image_generate").JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));
    }

    [Fact]
    public async Task ImagesAreGeneratedListedAndBadArgumentsAreRefused()
    {
        var key = await KeyAsync("mcp", "image");
        await using var client = await ConnectAsync(key);
        using var http = _brain.Factory.KeyClient(key);

        var started = Structured(await client.CallToolAsync("image_generate", Args(("prompt", "a tool call"), ("seed", 5), ("count", 2))));
        var id = started.GetProperty("id").GetGuid();
        Assert.NotEqual(Guid.Empty, started.GetProperty("taskId").GetGuid());

        JsonElement listed = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            listed = Structured(await client.CallToolAsync("image_list_generations", Args(("state", "Succeeded"))));
            return listed.GetProperty("generations").GetArrayLength() == 1;
        }));
        var generation = listed.GetProperty("generations")[0];
        Assert.Equal(id, generation.GetProperty("id").GetGuid());
        Assert.Equal("a tool call", generation.GetProperty("prompt").GetString());
        Assert.Equal(5, generation.GetProperty("seed").GetInt64());
        var urls = generation.GetProperty("mediaUrls").EnumerateArray().Select(u => u.GetString()).ToList();
        Assert.Equal(2, urls.Count);
        Assert.Equal($"/api/media/{generation.GetProperty("mediaIds")[0].GetGuid()}", urls[0]);
        Assert.Equal(HttpStatusCode.OK, (await http.GetAsync(urls[1])).StatusCode);

        // the image-to-image source goes through the same tool, with the 'edit' role
        var edit = generation.GetProperty("mediaIds")[0].GetGuid();
        var next = Structured(await client.CallToolAsync("image_generate", Args(("prompt", "and then"), ("edit_media_id", edit), ("strength", 0.4))));
        Assert.NotEqual(id, next.GetProperty("id").GetGuid());
        var done = await ImageBrain.WaitAsync(http, next.GetProperty("id").GetGuid());
        var echo = await ImageBrain.EchoAsync(http, ImageBrain.MediaIds(done)[0]);
        Assert.Equal("edit", Assert.Single(echo.GetProperty("references").EnumerateArray()).GetProperty("Role").GetString());
        Assert.Equal(0.4, echo.GetProperty("strength").GetDouble(), 3);

        Assert.Contains("prompt", await RefusalAsync(client, "image_generate", Args(("prompt", " "))));
        Assert.Contains("nope", await RefusalAsync(client, "image_generate", Args(("prompt", "x"), ("model", "nope"))));
        Assert.Contains("count", await RefusalAsync(client, "image_generate", Args(("prompt", "x"), ("count", 99))));
        Assert.Contains("state", await RefusalAsync(client, "image_list_generations", Args(("state", "weird"))));
    }

    private static async Task<string> RefusalAsync(McpClient client, string tool, Dictionary<string, object?> args)
    {
        try
        {
            var result = await client.CallToolAsync(tool, args);
            Assert.True(result.IsError, $"{tool} was not refused");
            return string.Concat(result.Content.OfType<TextContentBlock>().Select(b => b.Text));
        }
        catch (McpException e)
        {
            return e.Message;
        }
    }
}
