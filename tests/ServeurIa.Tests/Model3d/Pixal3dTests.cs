using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Modules.Model3d;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;
using ServeurIa.Tests.Image;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Model3d;

public sealed class Pixal3dManifestTests
{
    [Fact]
    public void TheManifestOfTheRepositoryIsValidAndNamesTheEngineTheServiceCalls()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "ServeurIa.slnx")))
        {
            root = root.Parent;
        }

        var result = ManifestLoader.LoadFile(Path.Combine(root!.FullName, "modules", "3d", "engines", "pixal3d", "engine.yaml"));

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        var manifest = result.Manifest!;
        Assert.Equal(Model3dRules.Pixal3dEngineId, manifest.Id);
        Assert.Equal(Model3dService.Module, manifest.Module);
        Assert.Equal(new GpuRange(2, 2), manifest.Requirements.Gpus);
        Assert.Equal(1, manifest.Requirements.MaxConcurrency);
        Assert.Equal(RuntimeKind.PythonVenv, manifest.Runtime.Kind);
        Assert.Empty(manifest.Models);
    }
}

public sealed class Pixal3dRulesTests
{
    private static readonly Guid Image = Guid.NewGuid();

    private static Model3dRequest Pixal(Guid? mesh = null, Dictionary<string, Guid>? views = null, bool? symmetric = null, string? resolution = null,
        int? seed = null, int? faces = null, int? textureSize = null, StageSteps? steps = null, StageGuidance? guidance = null, double? fov = null) =>
        new(Image, mesh, views, symmetric, resolution, seed, faces, textureSize, null, "pixal3d", steps, guidance, fov);

    [Fact]
    public void AnEmptyRequestTakesTheDefaultsOfPixal3d()
    {
        var settings = Model3dRules.Validate(Pixal());

        Assert.Equal("pixal3d", settings.Engine);
        Assert.False(settings.Texturing);
        Assert.Equal("1536_cascade", settings.Resolution);
        Assert.Equal(42, settings.Seed);
        Assert.Equal(1_000_000, settings.Faces);
        Assert.Equal(4096, settings.TextureSize);
        Assert.True(settings.RemoveBackground);
        Assert.False(settings.Symmetric);
        Assert.Null(settings.Fov);
        Assert.Equal(new Sampling(12, 12, 12, 7.5, 7.5, 1.0), settings.Sampling);
    }

    [Fact]
    public void AnEmptyRequestStaysTrellis2()
    {
        var settings = Model3dRules.Validate(new Model3dRequest(Image));

        Assert.Equal("trellis2", settings.Engine);
        Assert.Null(settings.Sampling);
    }

    [Fact]
    public void EveryDocumentedValueIsAccepted()
    {
        foreach (var resolution in Model3dRules.PixalResolutions)
        {
            Model3dRules.Validate(Pixal(resolution: resolution));
        }

        foreach (var size in Model3dRules.TextureSizes)
        {
            Model3dRules.Validate(Pixal(textureSize: size));
        }

        var views = Model3dRules.Views.ToDictionary(v => v, _ => Guid.NewGuid());
        var settings = Model3dRules.Validate(Pixal(
            views: views, symmetric: false, seed: int.MaxValue, faces: 10_000, fov: 10,
            steps: new StageSteps(4, 50, 12), guidance: new StageGuidance(1, 15, 2.5)));

        Assert.Equal(3, settings.Views.Count);
        Assert.Equal(10, settings.Fov);
        Assert.Equal(new Sampling(4, 50, 12, 1, 15, 2.5), settings.Sampling);
        Assert.Equal(120, Model3dRules.Validate(Pixal(fov: 120)).Fov);
    }

    public static TheoryData<Model3dRequest, string> Refused() => new()
    {
        { Pixal(mesh: Guid.NewGuid()), "maillage" },
        { Pixal(symmetric: true), "symétrie" },
        { Pixal(resolution: "512"), "Résolution" },
        { Pixal(resolution: "1024"), "Résolution" },
        { Pixal(seed: -1), "graine" },
        { Pixal(faces: 9_999), "faces" },
        { Pixal(faces: 1_000_001), "faces" },
        { Pixal(textureSize: 512), "texture" },
        { Pixal(views: new() { ["face"] = Guid.NewGuid() }), "Vue inconnue" },
        { Pixal(steps: new StageSteps(Structure: 3)), "structure" },
        { Pixal(steps: new StageSteps(Shape: 51)), "forme" },
        { Pixal(steps: new StageSteps(Texture: 0)), "texture" },
        { Pixal(guidance: new StageGuidance(Structure: 0.5)), "structure" },
        { Pixal(guidance: new StageGuidance(Shape: 15.5)), "forme" },
        { Pixal(guidance: new StageGuidance(Texture: double.NaN)), "texture" },
        { Pixal(fov: 9), "champ de vision" },
        { Pixal(fov: 121), "champ de vision" },
        { Pixal(fov: double.PositiveInfinity), "champ de vision" },
        { new Model3dRequest(Image, Engine: "midjourney"), "Moteur inconnu" },
        { new Model3dRequest(Image, Steps: new StageSteps(Shape: 12)), "Pixal3D" },
        { new Model3dRequest(Image, Guidance: new StageGuidance(Shape: 7)), "Pixal3D" },
        { new Model3dRequest(Image, Fov: 30), "Pixal3D" },
    };

    [Theory]
    [MemberData(nameof(Refused))]
    public void ABadRequestIsRefusedWithAFrenchMessage(Model3dRequest body, string expected)
    {
        var error = Assert.Throws<Model3dException>(() => Model3dRules.Validate(body));

        Assert.Equal(400, error.Status);
        Assert.Contains(expected, error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheEngineStagesHaveFrenchLabels()
    {
        Assert.Equal("Forme (haute résolution)", Model3dService.PixalStage("shape_hr"));
        Assert.Equal("Chargement du pipeline sur les cartes", Model3dService.PixalStage("swap"));
        Assert.Equal("inconnue", Model3dService.PixalStage("inconnue"));
    }
}

/// <summary>
/// The whole brain on a simulated two-card host with the real FakeEngine standing in for the resident engine "model3d-pixal3d". The GLB it
/// writes holds the request it received under <c>asset.extras.echo</c>, see <see cref="Echo"/>.
/// </summary>
public sealed class Pixal3dEngineTests : IDisposable
{
    private readonly BrainFactory _factory;

    private HttpClient? _admin;

    public Pixal3dEngineTests()
    {
        _factory = new BrainFactory(configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        var dir = Path.Combine(_factory.EnginesDir, "model3d-pixal3d");
        Directory.CreateDirectory(dir);
        File.WriteAllText(
            Path.Combine(dir, "engine.yaml"),
            $$"""
            id: model3d-pixal3d
            module: 3d
            version: 0.1.0
            runtime:
              kind: dotnet
              command: ["dotnet", "{{bin}}/ServeurIa.FakeEngine.dll", "--socket", "{socket}"]
              workingDir: "{{bin}}"
            requirements:
              gpus: { min: 0, max: 1 }
              vramMibPerGpu: 0
              hostRamMib: 256
              startupTimeoutSeconds: 30
            profiles:
              normal: { args: [] }
            models: []
            """);
    }

    public void Dispose()
    {
        _admin?.Dispose();
        _factory.Dispose();
    }

    private async Task<HttpClient> AdminAsync() => _admin ??= await _factory.AdminAsync();

    private async Task<JsonElement> WaitTaskAsync(Guid taskId, string state)
    {
        var admin = await AdminAsync();
        JsonElement last = default;
        Assert.True(
            await BrainFactory.WaitUntil(
                async () =>
                {
                    last = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
                    return last.GetProperty("state").GetString() == state;
                },
                seconds: 90),
            $"never reached {state}: {last}");
        return last;
    }

    /// <summary>What the fake engine received for a model, read back from the <c>asset.extras.echo</c> of the GLB.</summary>
    private static JsonElement Echo(byte[] glb)
    {
        var length = BinaryPrimitives.ReadInt32LittleEndian(glb.AsSpan(12));
        using var json = JsonDocument.Parse(glb.AsMemory(20, length));
        return JsonDocument.Parse(json.RootElement.GetProperty("asset").GetProperty("extras").GetProperty("echo").GetString()!).RootElement.Clone();
    }

    private async Task<Guid> StartAsync(object body)
    {
        var admin = await AdminAsync();
        var accepted = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/3d/models", body), HttpStatusCode.Accepted);
        return accepted.GetProperty("taskId").GetGuid();
    }

    [Fact]
    public async Task TheOptionsSayPixal3dIsInstalled()
    {
        var admin = await AdminAsync();

        var options = await admin.GetFromJsonAsync<JsonElement>("/api/3d/options");

        var engines = options.GetProperty("engines").EnumerateArray().ToDictionary(e => e.GetProperty("id").GetString()!, e => e.GetProperty("available").GetBoolean());
        Assert.True(engines["pixal3d"]);
        Assert.False(engines["trellis2"]);
    }

    [Fact]
    public async Task ASingleImageIsModelledUnderALeaseAndTheGlbLandsInTheLibrary()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        var taskId = await StartAsync(new
        {
            imageId = picture,
            engine = "pixal3d",
            resolution = "1024_cascade",
            seed = 7,
            faces = 50_000,
            textureSize = 2048,
            removeBackground = false,
            fov = 35,
            steps = new { shape = 20 },
            guidance = new { texture = 2 },
        });
        var task = await WaitTaskAsync(taskId, "Succeeded");

        Assert.Equal("3d", task.GetProperty("module").GetString());
        var result = JsonDocument.Parse(task.GetProperty("resultJson").GetString()!).RootElement;
        Assert.Equal("pixal3d", result.GetProperty("engine").GetString());
        Assert.Equal(picture, result.GetProperty("imageId").GetGuid());
        var echo = Echo(await admin.GetByteArrayAsync($"/api/media/{result.GetProperty("mediaId").GetGuid()}"));
        Assert.Equal("1024_cascade", echo.GetProperty("pipelineType").GetString());
        Assert.Equal(7, echo.GetProperty("seed").GetInt32());
        Assert.Equal(50_000, echo.GetProperty("faces").GetInt32());
        Assert.Equal(2048, echo.GetProperty("textureSize").GetInt32());
        Assert.False(echo.TryGetProperty("removeBackground", out _)); // proto3 JSON leaves out a false
        Assert.Equal(35, echo.GetProperty("fovDegrees").GetDouble());
        Assert.Equal(20, echo.GetProperty("shape").GetProperty("steps").GetInt32());
        Assert.Equal(12, echo.GetProperty("structure").GetProperty("steps").GetInt32());
        Assert.Equal(7.5, echo.GetProperty("structure").GetProperty("guidance").GetDouble());
        Assert.Equal(2, echo.GetProperty("texture").GetProperty("guidance").GetDouble());
        Assert.False(echo.TryGetProperty("views", out _));

        var scheduler = await admin.GetFromJsonAsync<JsonElement>("/api/scheduler");
        Assert.Contains(scheduler.GetProperty("instances").EnumerateArray(), i => i.GetProperty("engineId").GetString() == "model3d-pixal3d");
    }

    [Fact]
    public async Task SideViewsReachTheEngineByTheirFrenchNames()
    {
        var admin = await AdminAsync();
        var front = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync("face.png"));
        var left = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync("gauche.png"));

        var taskId = await StartAsync(new { imageId = front, engine = "pixal3d", views = new { gauche = left } });
        var task = await WaitTaskAsync(taskId, "Succeeded");

        var mediaId = JsonDocument.Parse(task.GetProperty("resultJson").GetString()!).RootElement.GetProperty("mediaId").GetGuid();
        var views = Echo(await admin.GetByteArrayAsync($"/api/media/{mediaId}")).GetProperty("views");
        Assert.Equal(["gauche"], views.EnumerateObject().Select(v => v.Name));
    }

    [Fact]
    public async Task AnEngineFailureBecomesTheMessageOfTheTask()
    {
        var admin = await AdminAsync();
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        var taskId = await StartAsync(new { imageId = picture, engine = "pixal3d", seed = 13 });
        var task = await WaitTaskAsync(taskId, "Failed");

        Assert.Contains("manque de mémoire", task.GetProperty("error").GetString(), StringComparison.Ordinal);
    }
}
