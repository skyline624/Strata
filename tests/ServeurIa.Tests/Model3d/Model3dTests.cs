using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Modules.Model3d;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Image;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Model3d;

public sealed class Model3dRulesTests
{
    private static readonly Guid Image = Guid.NewGuid();

    [Fact]
    public void AnEmptyRequestTakesTheDefaultsOfTheScript()
    {
        var settings = Model3dRules.Validate(new Model3dRequest(Image));

        Assert.False(settings.Texturing);
        Assert.Equal("512", settings.Resolution);
        Assert.Equal(42, settings.Seed);
        Assert.Equal(100_000, settings.Faces);
        Assert.Equal(1024, settings.TextureSize);
        Assert.True(settings.RemoveBackground);
        Assert.False(settings.Symmetric);
        Assert.Empty(settings.Views);
    }

    [Fact]
    public void EveryDocumentedValueIsAccepted()
    {
        foreach (var resolution in Model3dRules.Resolutions)
        {
            Model3dRules.Validate(new Model3dRequest(Image, Resolution: resolution));
        }

        foreach (var size in Model3dRules.TextureSizes)
        {
            Model3dRules.Validate(new Model3dRequest(Image, TextureSize: size));
        }

        var views = Model3dRules.Views.ToDictionary(v => v, _ => Guid.NewGuid());
        Assert.Equal(3, Model3dRules.Validate(new Model3dRequest(Image, Views: views, Symmetric: true, Seed: int.MaxValue, Faces: 1_000_000)).Views.Count);
        Assert.True(Model3dRules.Validate(new Model3dRequest(Image, MeshId: Guid.NewGuid(), Resolution: "1024")).Texturing);
    }

    public static TheoryData<Model3dRequest, string> Refused() => new()
    {
        { new Model3dRequest(Image, Resolution: "2048"), "Résolution" },
        { new Model3dRequest(Image, Resolution: "1024_cascade", MeshId: Guid.NewGuid()), "Résolution" },
        { new Model3dRequest(Image, Seed: -1), "graine" },
        { new Model3dRequest(Image, Faces: 9_999), "faces" },
        { new Model3dRequest(Image, Faces: 1_000_001), "faces" },
        { new Model3dRequest(Image, TextureSize: 3000), "texture" },
        { new Model3dRequest(Image, Views: new() { ["face"] = Guid.NewGuid() }), "Vue inconnue" },
        { new Model3dRequest(Image, Views: new() { ["dessus"] = Guid.NewGuid() }), "Vue inconnue" },
        { new Model3dRequest(Image, Symmetric: true), "symétrie" },
        { new Model3dRequest(Image, Symmetric: true, Views: new() { ["arriere"] = Guid.NewGuid() }), "symétrie" },
        { new Model3dRequest(Image, MeshId: Guid.NewGuid(), Views: new() { ["gauche"] = Guid.NewGuid() }), "texturer" },
        { new Model3dRequest(Image, MeshId: Guid.NewGuid(), Symmetric: true), "texturer" },
        { new Model3dRequest(Image, MeshId: Guid.NewGuid(), Faces: 50_000), "texturage" },
    };

    [Theory]
    [MemberData(nameof(Refused))]
    public void ABadRequestIsRefusedWithAFrenchMessage(Model3dRequest body, string expected)
    {
        var error = Assert.Throws<Model3dException>(() => Model3dRules.Validate(body));

        Assert.Equal(400, error.Status);
        Assert.Contains(expected, error.Message, StringComparison.Ordinal);
    }
}

public sealed class Model3dStepFilesTests
{
    [Fact]
    public void AStepOfTheScriptBecomesAFrenchStage()
    {
        Assert.Equal((3L, 8L, "Structure 3D"), Model3dService.ReadProgress("""{"pas": 3, "total": 8, "etape": "structure"}"""));
        Assert.Equal((7L, 7L, "Finalisation"), Model3dService.ReadProgress("""{"pas": 7, "total": 7, "etape": "fin"}"""));
        Assert.Null(Model3dService.ReadProgress(""));
        Assert.Null(Model3dService.ReadProgress("""{"pas": 3"""));
        Assert.Null(Model3dService.ReadProgress("""{"etape": "forme"}"""));
    }

    [Fact]
    public void TheMessageOfErreurJsonIsWhatTheTaskReports()
    {
        Assert.Equal(
            "La carte graphique manque de mémoire pour cette résolution.",
            Model3dService.ReadFailure("""{"code": "memoire_gpu_insuffisante", "message": "La carte graphique manque de mémoire pour cette résolution.", "details": {}, "action": "choisir_une_resolution_inferieure", "reessayable": false}"""));
        Assert.Null(Model3dService.ReadFailure(null));
        Assert.Null(Model3dService.ReadFailure("""{"code": "x"}"""));
        Assert.Null(Model3dService.ReadFailure("""{"message": ""}"""));
    }
}

/// <summary>The 3D routes, scope and MCP tools. Nothing here reaches the GPU: every request stops at validation or at the library lookup.</summary>
public sealed class Model3dApiTests : IDisposable
{
    private readonly BrainFactory _factory = new();

    private HttpClient? _admin;

    public void Dispose()
    {
        _admin?.Dispose();
        _factory.Dispose();
    }

    private async Task<HttpClient> AdminAsync() => _admin ??= await _factory.AdminAsync();

    private async Task<McpClient> ConnectAsync(params string[] scopes)
    {
        var http = _factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", await _factory.CreateKeyAsync(await AdminAsync(), scopes));
        return await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));
    }

    [Fact]
    public async Task TheOptionsListWhatEachEngineAccepts()
    {
        var admin = await AdminAsync();

        var options = await admin.GetFromJsonAsync<JsonElement>("/api/3d/options");

        Assert.Equal("trellis2", options.GetProperty("defaultEngine").GetString());
        var engines = options.GetProperty("engines").EnumerateArray().ToDictionary(e => e.GetProperty("id").GetString()!);
        Assert.Equal(["trellis2", "pixal3d"], engines.Keys);
        var trellis = engines["trellis2"];
        Assert.Equal(["512", "1024", "1024_cascade", "1536_cascade"], trellis.GetProperty("resolutions").EnumerateArray().Select(r => r.GetString()));
        Assert.Equal(["512", "1024"], trellis.GetProperty("texturingResolutions").EnumerateArray().Select(r => r.GetString()));
        Assert.Equal(["arriere", "gauche", "droite"], trellis.GetProperty("views").EnumerateArray().Select(r => r.GetString()));
        Assert.Equal(100_000, trellis.GetProperty("faces").GetProperty("default").GetInt32());
        Assert.Equal(42, trellis.GetProperty("seed").GetProperty("default").GetInt32());
        Assert.True(trellis.GetProperty("supports").GetProperty("texturing").GetBoolean());
        var pixal = engines["pixal3d"];
        Assert.Equal(["1024_cascade", "1536_cascade"], pixal.GetProperty("resolutions").EnumerateArray().Select(r => r.GetString()));
        Assert.Equal("1536_cascade", pixal.GetProperty("defaults").GetProperty("resolution").GetString());
        Assert.Equal(1_000_000, pixal.GetProperty("faces").GetProperty("default").GetInt32());
        Assert.Equal(12, pixal.GetProperty("steps").GetProperty("default").GetInt32());
        Assert.Equal(7.5, pixal.GetProperty("guidance").GetProperty("defaults").GetProperty("shape").GetDouble());
        Assert.False(pixal.GetProperty("supports").GetProperty("texturing").GetBoolean());
        Assert.True(pixal.GetProperty("supports").GetProperty("sampling").GetBoolean());
        // No engine is installed in this brain: the console greys both out.
        Assert.All(engines.Values, e => Assert.False(e.GetProperty("available").GetBoolean()));
    }

    [Fact]
    public async Task Pixal3dIsRefusedWhenItsEngineIsNotInstalled()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        var response = await admin.PostAsJsonAsync("/api/3d/models", new { imageId = picture, engine = "pixal3d" });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        Assert.Contains("Pixal3D", (await VideoBrain.Json(response, HttpStatusCode.ServiceUnavailable)).GetProperty("title").GetString(), StringComparison.Ordinal);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/3d/models", new { imageId = picture, engine = "pixal3d", meshId = picture })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/3d/models", new { imageId = picture, engine = "pixal3d", steps = new { shape = 2 } })).StatusCode);
    }

    [Fact]
    public async Task TheRoutesNeedTheThreeDScopeAndTheOldRouteIsGone()
    {
        var admin = await AdminAsync();
        using var threeD = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "3d"));
        using var image = _factory.KeyClient(await _factory.CreateKeyAsync(admin, "image"));
        using var anonymous = _factory.NewClient();

        Assert.Equal(HttpStatusCode.OK, (await threeD.GetAsync("/api/3d/options")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await image.GetAsync("/api/3d/options")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await image.PostAsJsonAsync("/api/3d/models", new { imageId = Guid.NewGuid() })).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync("/api/3d/options")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsJsonAsync("/api/image/models-3d", new { imageId = Guid.NewGuid() })).StatusCode);
    }

    [Fact]
    public async Task ABadRequestIsRefusedBeforeAnyTaskStarts()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        async Task<HttpResponseMessage> Post(object body) => await admin.PostAsJsonAsync("/api/3d/models", body);

        var refused = await Post(new { imageId = picture, resolution = "4096" });
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Contains("Résolution", (await VideoBrain.Json(refused, HttpStatusCode.BadRequest)).GetProperty("title").GetString(), StringComparison.Ordinal);
        Assert.Equal(HttpStatusCode.BadRequest, (await Post(new { imageId = picture, views = new { dessus = picture } })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await Post(new { imageId = picture, symmetric = true })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await Post(new { imageId = picture, faces = 5 })).StatusCode);
        // The image must exist, belong to the caller and be an image; a mesh must be a model.
        Assert.Equal(HttpStatusCode.NotFound, (await Post(new { imageId = Guid.NewGuid() })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await Post(new { imageId = picture, meshId = picture })).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await Post(new { imageId = picture, views = new { gauche = Guid.NewGuid() } })).StatusCode);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/tasks") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task TheToolsAreListedOnlyForAKeyWithTheThreeDScopeAndApplyTheSameRules()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        await using var modeler = await ConnectAsync("mcp", "3d");
        await using var painter = await ConnectAsync("mcp", "image");

        Assert.Equal(["model3d_generate", "model3d_status"], (await modeler.ListToolsAsync()).Select(t => t.Name).Where(n => n.StartsWith("model3d_", StringComparison.Ordinal)).Order());
        Assert.DoesNotContain(await painter.ListToolsAsync(), t => t.Name.StartsWith("model3d_", StringComparison.Ordinal));
        Assert.Contains("image_media_id", (await modeler.ListToolsAsync()).Single(t => t.Name == "model3d_generate").JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));

        Assert.Contains("Résolution", await RefusalAsync(modeler, "model3d_generate", new() { ["image_media_id"] = picture, ["resolution"] = "8192" }), StringComparison.Ordinal);
        Assert.Contains("symétrie", await RefusalAsync(modeler, "model3d_generate", new() { ["image_media_id"] = picture, ["symmetric"] = true }), StringComparison.Ordinal);
        Assert.Contains("Pixal3D", await RefusalAsync(modeler, "model3d_generate", new() { ["image_media_id"] = picture, ["fov"] = 30 }), StringComparison.Ordinal);
        Assert.Contains("pas", await RefusalAsync(modeler, "model3d_generate", new() { ["image_media_id"] = picture, ["engine"] = "pixal3d", ["shape_steps"] = 2 }), StringComparison.Ordinal);
        Assert.Contains("Unknown", await RefusalAsync(modeler, "model3d_status", new() { ["task_id"] = Guid.NewGuid() }), StringComparison.Ordinal);
    }

    [Fact]
    public async Task ADisabledModuleRefusesGenerationOnTheRouteAndInTheTool()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        await using var modeler = await ConnectAsync("mcp", "3d");
        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/modules", new { enabled = new[] { "llm" } })).StatusCode);

        var response = await admin.PostAsJsonAsync("/api/3d/models", new { imageId = picture });

        Assert.Equal(HttpStatusCode.ServiceUnavailable, response.StatusCode);
        Assert.Contains("disabled", await RefusalAsync(modeler, "model3d_generate", new() { ["image_media_id"] = picture }), StringComparison.Ordinal);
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
