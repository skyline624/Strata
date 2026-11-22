using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Image;

/// <summary>The caption of a dataset image: a vision model of the LLM module (the real FakeEngine) reads the image.</summary>
public sealed class ImageCaptionTests : IDisposable
{
    private readonly ImageBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    [Fact]
    public async Task TheImageReachesTheEngineAndTheCleanedCaptionComesBack()
    {
        // A declared model has unknown capabilities until its engine runs, which is enough to be chosen for an image.
        _brain.Write("fake-llm", "llm", "fake-vision");
        using var admin = await _brain.Factory.AdminAsync();
        var id = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        // [fake:request] makes the fake engine describe what it received.
        var seen = await Caption(admin, id, "[fake:request]");
        var request = JsonDocument.Parse(seen).RootElement;
        var image = Assert.Single(request.GetProperty("images").EnumerateArray());
        Assert.Equal("image/png", image.GetProperty("MimeType").GetString());
        Assert.True(image.GetProperty("Length").GetInt32() > 0);
        Assert.Equal("none", request.GetProperty("reasoning").GetString());
        Assert.Contains("never write that word", request.GetProperty("system").GetString());

        // Quotes around the answer are removed.
        Assert.Equal("A woman smiling, seen from the side.", await Caption(admin, id, "<reply>\"A woman smiling, seen from the side.\"</reply>"));
    }

    [Fact]
    public async Task WithoutAnyLanguageModelTheAnswerIsAConflict()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var id = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        var response = await admin.PostAsJsonAsync("/api/image/characters/caption", new { id });

        Assert.Equal(HttpStatusCode.Conflict, response.StatusCode);
    }

    [Fact]
    public async Task AnImageOfAnotherAccountIsNotFound()
    {
        _brain.Write("fake-llm", "llm", "fake-vision");
        using var admin = await _brain.Factory.AdminAsync();
        var id = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        using var other = await _brain.UserAsync(admin, "bob");

        Assert.Equal(HttpStatusCode.NotFound, (await other.PostAsJsonAsync("/api/image/characters/caption", new { id })).StatusCode);
    }

    private static async Task<string> Caption(HttpClient client, Guid id, string identity)
    {
        var response = await client.PostAsJsonAsync("/api/image/characters/caption", new { id, identity });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return (await response.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("caption").GetString()!;
    }
}
