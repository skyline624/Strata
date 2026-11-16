using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Music;

/// <summary>The Music MCP tools through the official client, on the real services and the FakeEngine.</summary>
public sealed class MusicMcpTests : IDisposable
{
    private readonly MusicBrain _brain = new();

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
    public async Task TheToolsAreListedOnlyForAKeyWithTheMusicScope()
    {
        await using var music = await ConnectAsync(await KeyAsync("mcp", "music"));
        await using var video = await ConnectAsync(await KeyAsync("mcp", "video"));

        var listed = await music.ListToolsAsync();

        Assert.Equal(["music_assemble_playlist", "music_draft_publication", "music_generate_song", "music_list_playlists", "music_list_songs"], listed.Select(t => t.Name).Where(n => n.StartsWith("music_", StringComparison.Ordinal)).Order());
        Assert.DoesNotContain(await video.ListToolsAsync(), t => t.Name.StartsWith("music_", StringComparison.Ordinal));
        Assert.Contains("playlist_id", listed.Single(t => t.Name == "music_assemble_playlist").JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));
    }

    [FfmpegFact]
    public async Task APlaylistIsListedAssembledAndDraftedThroughTheTools()
    {
        await using var owner = await ConnectAsync(await KeyAsync("mcp", "music"));
        var admin = _admin!;
        var (id, tracks, _) = await _brain.PlaylistOfTonesAsync(admin, "mcp list", "wav", ("First", 2, 300), ("Second", 3, 400));
        await MusicBrain.PatchAsync(admin, $"/api/music/playlists/{id}/tracks/{tracks[0]}", new { notes = "<reply>{\"titles\": [\"Chrome Dawn\", \"Night Pulse\"]}</reply>" });
        await MusicBrain.PatchAsync(admin, $"/api/music/playlists/{id}/tracks/{tracks[1]}", new { notes = "<reply>{\"titles\": [\"Glass Rain\"]}</reply>" });

        var started = Structured(await owner.CallToolAsync("music_assemble_playlist", Args(("playlist_id", id), ("format", "wav"), ("fade_seconds", 0.5))));
        Assert.Equal(id, started.GetProperty("id").GetGuid());
        Assert.NotEqual(Guid.Empty, started.GetProperty("taskId").GetGuid());

        JsonElement listed = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            listed = Structured(await owner.CallToolAsync("music_list_playlists", Args(("limit", 5))));
            return listed.GetProperty("playlists")[0].GetProperty("state").GetString() == "assembled";
        }));
        var playlist = listed.GetProperty("playlists")[0];
        Assert.Equal("mcp list", playlist.GetProperty("name").GetString());
        Assert.Equal(2, playlist.GetProperty("trackCount").GetInt32());
        Assert.Equal(2, playlist.GetProperty("retainedCount").GetInt32());
        Assert.Equal("00:00 First\n00:01 Second", playlist.GetProperty("chaptersText").GetString());
        Assert.StartsWith("/api/media/", playlist.GetProperty("assemblyUrl").GetString(), StringComparison.Ordinal);
        Assert.False(playlist.TryGetProperty("videoUrl", out var videoUrl) && videoUrl.ValueKind != JsonValueKind.Null);

        var drafted = Structured(await owner.CallToolAsync("music_draft_publication", Args(("playlist_id", id), ("parts", new[] { "trackTitles" }))));
        Assert.Equal(id, drafted.GetProperty("id").GetGuid());
        var done = await MusicBrain.WaitAsync(admin, id, "draft");
        Assert.Equal(new[] { "Chrome Dawn", "Night Pulse" }, done.GetProperty("tracks")[0].GetProperty("titleProposals").EnumerateArray().Select(x => x.GetString()));
        Assert.Equal(new[] { "Glass Rain" }, done.GetProperty("tracks")[1].GetProperty("titleProposals").EnumerateArray().Select(x => x.GetString()));

        Assert.Contains("not found", await RefusalAsync(owner, "music_assemble_playlist", Args(("playlist_id", Guid.NewGuid()))));
        Assert.Contains("format", await RefusalAsync(owner, "music_assemble_playlist", Args(("playlist_id", id), ("format", "ogg"))));
        Assert.Contains("Unknown part", await RefusalAsync(owner, "music_draft_publication", Args(("playlist_id", id), ("parts", new[] { "bogus" }))));
    }

    [Fact]
    public async Task APlaylistWithoutRetainedTakeIsRefusedWithItsReason()
    {
        await using var client = await ConnectAsync(await KeyAsync("mcp", "music"));
        var id = (await MusicBrain.CreateAsync(_admin!, "empty")).GetProperty("id").GetGuid();

        Assert.Contains("retained take", await RefusalAsync(client, "music_assemble_playlist", Args(("playlist_id", id))));
        Assert.Contains("Add tracks", await RefusalAsync(client, "music_draft_publication", Args(("playlist_id", id))));
        var all = Structured(await client.CallToolAsync("music_list_playlists", Args()));
        Assert.Equal("draft", all.GetProperty("playlists")[0].GetProperty("state").GetString());
    }

    [Fact]
    public async Task ASongIsGeneratedAndListedThroughTheToolsAndBadArgumentsAreRefused()
    {
        var key = await KeyAsync("mcp", "music");
        await using var client = await ConnectAsync(key);
        using var http = _brain.Factory.KeyClient(key);

        var started = Structured(await client.CallToolAsync("music_generate_song", Args(("lyrics", "[verse] Tool call"), ("style", "jazz, piano"), ("steps", 4), ("seed", 5), ("cfg", 1.5))));
        var id = started.GetProperty("id").GetGuid();
        Assert.NotEqual(Guid.Empty, started.GetProperty("taskId").GetGuid());

        JsonElement listed = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            listed = Structured(await client.CallToolAsync("music_list_songs", Args(("state", "Succeeded"))));
            return listed.GetProperty("songs").GetArrayLength() == 1;
        }));
        var song = listed.GetProperty("songs")[0];
        Assert.Equal(id, song.GetProperty("id").GetGuid());
        Assert.Equal("jazz, piano", song.GetProperty("style").GetString());
        Assert.Equal(5, song.GetProperty("seed").GetInt64());
        Assert.Contains("cfg=1.5", song.GetProperty("abcScore").GetString(), StringComparison.Ordinal);
        Assert.Equal($"/api/media/{song.GetProperty("mediaId").GetGuid()}", song.GetProperty("mediaUrl").GetString());
        Assert.Equal(HttpStatusCode.OK, (await http.GetAsync(song.GetProperty("mediaUrl").GetString())).StatusCode);

        Assert.Contains("lyrics", await RefusalAsync(client, "music_generate_song", Args(("lyrics", " "), ("style", "x"))));
        Assert.Contains("style", await RefusalAsync(client, "music_generate_song", Args(("lyrics", "la"), ("style", " "))));
        Assert.Contains("steps", await RefusalAsync(client, "music_generate_song", Args(("lyrics", "la"), ("style", "x"), ("steps", 2))));
        Assert.Contains("nope", await RefusalAsync(client, "music_generate_song", Args(("lyrics", "la"), ("style", "x"), ("model", "nope"))));
        Assert.Contains("state", await RefusalAsync(client, "music_list_songs", Args(("state", "weird"))));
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
