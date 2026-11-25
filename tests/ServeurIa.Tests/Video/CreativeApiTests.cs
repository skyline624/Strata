using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;
using ServeurIa.Tests.Image;

namespace ServeurIa.Tests.Video;

public sealed class CreativeApiTests : IDisposable
{
    private readonly VideoBrain brain = new();
    public void Dispose() => brain.Dispose();

    [Fact]
    public async Task DirectorRejectsDuplicateShotsAndScopesItsRunToOneAccount()
    {
        using var admin = await brain.Factory.AdminAsync();
        using var user = await brain.UserAsync(admin, "director-user");
        var shot = new { id = "opening", prompt = "A red sphere" };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/video/guided", new[] { shot, shot })).StatusCode);
        var run = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/video/guided", new[] { shot }));
        var control = new { runId = run.GetProperty("id").GetGuid(), paused = true };
        Assert.Equal(HttpStatusCode.Conflict, (await user.PostAsJsonAsync("/api/video/guided/control", control)).StatusCode);
        var paused = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/video/guided/control", control));
        Assert.True(paused.GetProperty("paused").GetBoolean());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LibraryRejectsA3dModelWithAnExternalBuffer(bool external)
    {
        using var admin = await brain.Factory.AdminAsync();
        var json = external
            ? """{"asset":{"version":"2.0"},"meshes":[{}],"buffers":[{"uri":"file:///tmp/model.bin"}]}"""
            : """{"asset":{"version":"2.0"},"meshes":[{}],"buffers":[{"byteLength":4}]}""";
        var bytes = Encoding.UTF8.GetBytes(json.PadRight((json.Length + 3) / 4 * 4));
        using var buffer = new MemoryStream();
        using var w = new BinaryWriter(buffer);
        w.Write(0x46546c67); w.Write(2); w.Write(32 + bytes.Length);
        w.Write(bytes.Length); w.Write(0x4e4f534a); w.Write(bytes);
        w.Write(4); w.Write(0x004e4942); w.Write(0);
        using var form = new MultipartFormDataContent();
        form.Add(new ByteArrayContent(buffer.ToArray()), "file", "scene.glb");
        var response = await admin.PostAsync("/api/media", form);
        if (external) Assert.Equal(HttpStatusCode.UnsupportedMediaType, response.StatusCode);
        else Assert.Equal("model", (await VideoBrain.Json(response)).GetProperty("kind").GetString());
    }

    [Fact]
    public async Task TrainingReservesBothCardsForH3AndOneForQwen()
    {
        // Les moteurs sont de faux moteurs ; l'entraînement lui-même échoue (pas de venv) mais le bail est pris avant.
        var bin = FakeEngineProcess.BinDir.Replace('\\', '/');
        foreach (var (id, module, gpus) in new[] { ("video-h3", "video", 0), ("image-qwen", "image", 0), ("image-creative-dual", "image", 2), ("image-creative", "image", 1) })
        {
            var dir = Path.Combine(brain.Factory.EnginesDir, id);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "engine.yaml"), $$"""
                id: {{id}}
                module: {{module}}
                version: 0.1.0
                runtime:
                  kind: dotnet
                  command: ["dotnet", "{{bin}}/ServeurIa.FakeEngine.dll", "--socket", "{socket}"]
                  workingDir: "{{bin}}"
                requirements:
                  gpus: { min: {{gpus}}, max: {{gpus}} }
                  vramMibPerGpu: 0
                  hostRamMib: 256
                  startupTimeoutSeconds: 30
                profiles:
                  normal: { args: [] }
                models: []
                """);
        }

        using var admin = await brain.Factory.AdminAsync();
        var image = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        foreach (var (model, engine, cards) in new[] { ("minimax-h3", "image-creative-dual", 2), ("qwen-image-2.1", "image-creative", 1) })
        {
            var body = new { identity = "perso", candidates = new[] { new { id = image, caption = "portrait" } }, steps = 1, model };
            Assert.Equal(HttpStatusCode.Accepted, (await admin.PostAsJsonAsync("/api/image/characters/train", body)).StatusCode);
            Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(
                brain.Scheduler.Snapshot.Instances.Any(i => i.EngineId == engine && i.Gpus.Count == cards))), $"{model}: no {engine} instance on {cards} card(s)");
            Assert.True(await brain.WaitUntilLeasesAreFreeAsync());
        }
    }

    [Fact]
    public async Task TrainingRejectsTheRetiredLtxModel()
    {
        using var admin = await brain.Factory.AdminAsync();
        var image = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());
        var body = new { identity = "perso", candidates = new[] { new { id = image, caption = "portrait" } }, steps = 1, model = "ltx-2.5" };
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/image/characters/train", body)).StatusCode);
    }
}
