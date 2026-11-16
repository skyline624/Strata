using System.Net.Http.Json;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Video;

/// <summary>The three Video MCP tools through the official client, on the real scheduler and the FakeEngine.</summary>
public sealed class VideoMcpTests : IDisposable
{
    private readonly VideoBrain _brain = new();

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
    public async Task TheToolsAreListedOnlyForAKeyWithTheVideoScope()
    {
        await using var studio = await ConnectAsync(await KeyAsync("mcp", "video"));
        await using var llm = await ConnectAsync(await KeyAsync("mcp", "llm"));

        var listed = await studio.ListToolsAsync();

        Assert.Equal(["video_create_montage", "video_generate", "video_list_sequences"], listed.Select(t => t.Name).Where(n => n.StartsWith("video_", StringComparison.Ordinal)).Order());
        Assert.DoesNotContain(await llm.ListToolsAsync(), t => t.Name.StartsWith("video_", StringComparison.Ordinal));
        var generate = listed.Single(t => t.Name == "video_generate");
        Assert.Contains("prompt", generate.JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));
    }

    [Fact]
    public async Task AVideoIsGeneratedListedAndBadArgumentsAreRefused()
    {
        await using var client = await ConnectAsync(await KeyAsync("mcp", "video"));

        var started = Structured(await client.CallToolAsync("video_generate", Args(("prompt", "a tool call"), ("seed", 5))));
        var id = started.GetProperty("id").GetGuid();
        Assert.NotEqual(Guid.Empty, started.GetProperty("taskId").GetGuid());

        JsonElement listed = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            listed = Structured(await client.CallToolAsync("video_list_sequences", Args(("state", "Succeeded"))));
            return listed.GetProperty("sequences").GetArrayLength() == 1;
        }));
        var sequence = listed.GetProperty("sequences")[0];
        Assert.Equal(id, sequence.GetProperty("id").GetGuid());
        Assert.Equal("a tool call", sequence.GetProperty("prompt").GetString());
        Assert.Equal(5, sequence.GetProperty("seed").GetInt64());
        Assert.Equal($"/api/media/{sequence.GetProperty("mediaId").GetGuid()}", sequence.GetProperty("mediaUrl").GetString());

        // the continuation goes through the same tool
        var next = Structured(await client.CallToolAsync("video_generate", Args(("prompt", "and then"), ("continue_from_sequence_id", id))));
        Assert.NotEqual(id, next.GetProperty("id").GetGuid());

        Assert.Contains("clip", await RefusalAsync(client, "video_create_montage", Args(("clips", Array.Empty<object>()))));
        Assert.Contains("prompt", await RefusalAsync(client, "video_generate", Args(("prompt", " "))));
        Assert.Contains("nope", await RefusalAsync(client, "video_generate", Args(("prompt", "x"), ("model", "nope"))));
        Assert.Contains("state", await RefusalAsync(client, "video_list_sequences", Args(("state", "weird"))));
    }

    [Fact]
    public async Task AMontageStartsFromTheLibrary()
    {
        var key = await KeyAsync("mcp", "video");
        await using var client = await ConnectAsync(key);
        using var http = _brain.Factory.KeyClient(key);
        var clip = await VideoBrain.ImportAsync(http, VideoBrain.Fixture);

        var started = Structured(await client.CallToolAsync("video_create_montage", Args(
            ("clips", new[] { new { media_id = clip, transition = "cut" } }),
            ("name", "from mcp"))));

        var url = $"/api/video/montages/{started.GetProperty("id").GetGuid()}";
        var montage = await http.GetFromJsonAsync<JsonElement>(url);
        Assert.Equal("from mcp", montage.GetProperty("name").GetString());
        Assert.Equal(clip, montage.GetProperty("items")[0].GetProperty("mediaId").GetGuid());
        // it ends, with ffmpeg or with an error, but never stays queued
        Assert.True(await BrainFactory.WaitUntil(async () =>
            (await http.GetFromJsonAsync<JsonElement>(url)).GetProperty("state").GetString() is "Succeeded" or "Failed"));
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
