using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;

namespace ServeurIa.Tests.Image;

/// <summary>Image generation through the real scheduler and the real FakeEngine process: library, deletion rules, scopes and account isolation.</summary>
public sealed class ImageApiTests : IDisposable
{
    private readonly ImageBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private BrainFactory Factory => _brain.Factory;

    private static async Task<bool> StageStartsWith(HttpClient client, Guid taskId, string stage) =>
        (await client.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("stage").GetString()?.StartsWith(stage, StringComparison.Ordinal) == true;

    private static async Task<HttpStatusCode> StatusOf(HttpClient client, string url) => (await client.GetAsync(url)).StatusCode;

    [Fact]
    public async Task ImagesAreGeneratedThroughTheSchedulerAndStoredInTheLibrary()
    {
        using var admin = await Factory.AdminAsync();

        var started = await ImageBrain.StartAsync(admin, new { model = "fake-image", prompt = "a lighthouse", seed = 7, count = 2, width = 512, height = 768, steps = 5 });
        Assert.Equal("Queued", started.GetProperty("state").GetString());
        Assert.Equal("fake-image", started.GetProperty("engineId").GetString());
        Assert.Equal("fake-image", started.GetProperty("modelId").GetString());
        Assert.Empty(started.GetProperty("mediaIds").EnumerateArray());
        var id = started.GetProperty("id").GetGuid();
        var done = await ImageBrain.WaitAsync(admin, id);

        Assert.Equal(7, done.GetProperty("seed").GetInt64());
        var stored = done.GetProperty("params");
        Assert.Equal("a lighthouse", stored.GetProperty("prompt").GetString());
        Assert.Equal(2, stored.GetProperty("count").GetInt32());
        Assert.Equal("fake-image", stored.GetProperty("model").GetString());
        Assert.False(stored.TryGetProperty("negativePrompt", out _), "what the caller left out is not stored");
        var ids = ImageBrain.MediaIds(done);
        Assert.Equal(2, ids.Length);
        Assert.NotEqual(ids[0], ids[1]);

        // images are PNGs of the library, content-addressed
        var media = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{ids[0]}/info");
        Assert.Equal("image", media.GetProperty("kind").GetString());
        Assert.Equal("image/png", media.GetProperty("mimeType").GetString());
        Assert.StartsWith("image-", media.GetProperty("originalName").GetString());
        var sha = media.GetProperty("sha256").GetString()!;
        Assert.True(File.Exists(Path.Combine(Factory.DataDir, "media", "library", sha[..2], sha + ".png")));

        // image i used seed + i, in order, and the engine received the request
        var first = await ImageBrain.EchoAsync(admin, ids[0]);
        var second = await ImageBrain.EchoAsync(admin, ids[1]);
        Assert.Equal(7, first.GetProperty("seed").GetInt32());
        Assert.Equal(8, second.GetProperty("seed").GetInt32());
        Assert.Equal(1, second.GetProperty("index").GetInt32());
        Assert.Equal("a lighthouse", first.GetProperty("prompt").GetString());
        Assert.Equal(512, first.GetProperty("width").GetInt32());
        Assert.Equal(5, first.GetProperty("steps").GetInt32());

        // the task carries the progress, ends first, and the lease is back
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{done.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("image", task.GetProperty("module").GetString());
        Assert.Equal("Batch", task.GetProperty("priority").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        Assert.Contains(ids[0].ToString(), task.GetProperty("resultJson").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.EngineId == "fake-image" && i.ProcessId > 0);
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task ProgressIsMappedOntoTheTaskBarWithTheStageKeysOfTheConsole()
    {
        using var admin = await Factory.AdminAsync();
        var started = await ImageBrain.StartAsync(admin, new { prompt = "slow", steps = 500, count = 2 });
        var taskId = started.GetProperty("taskId").GetGuid();

        var seen = new List<(long Done, string? Stage)>();
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
            seen.Add((task.GetProperty("progressDone").GetInt64(), task.GetProperty("stage").GetString()));
            return seen.Any(s => s.Stage?.StartsWith("denoise", StringComparison.Ordinal) == true && s.Done > 8);
        }));
        Assert.All(seen, s => Assert.InRange(s.Done, 0, 99));
        // the engine counts the denoising steps of the whole batch
        Assert.Matches(@"^denoise \d+/1000$", seen.Last(s => s.Stage?.StartsWith("denoise", StringComparison.Ordinal) == true).Stage!);
        await admin.PostAsync($"/api/tasks/{taskId}/cancel", null);
        await ImageBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), "Cancelled");
    }

    [Fact]
    public async Task ImagesArriveOneByOneAndACancelledGenerationKeepsThem()
    {
        using var admin = await Factory.AdminAsync();
        var started = await ImageBrain.StartAsync(admin, new { prompt = "HOLD after the first", count = 3, steps = 1 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();

        JsonElement partial = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            partial = await ImageBrain.GetAsync(admin, id);
            return ImageBrain.MediaIds(partial).Length == 1;
        }));
        Assert.Equal("Running", partial.GetProperty("state").GetString());
        var kept = ImageBrain.MediaIds(partial)[0];
        // the first image is readable while the engine still works on the batch
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{kept}"));
        await Task.Delay(300);
        Assert.Single(ImageBrain.MediaIds(await ImageBrain.GetAsync(admin, id)));
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync($"/api/tasks/{taskId}/cancel", null)).StatusCode);

        var cancelled = await ImageBrain.WaitAsync(admin, id, "Cancelled");
        Assert.NotEqual(JsonValueKind.Null, cancelled.GetProperty("endedAt").ValueKind);
        Assert.Equal([kept], ImageBrain.MediaIds(cancelled));
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{kept}"));
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));

        // the engine is free for the next request
        var next = await ImageBrain.StartAsync(admin, new { prompt = "quick one" });
        await ImageBrain.WaitAsync(admin, next.GetProperty("id").GetGuid());
    }

    [Fact]
    public async Task CancellingTheTaskStopsTheEngineAndFreesTheLease()
    {
        using var admin = await Factory.AdminAsync();
        var started = await ImageBrain.StartAsync(admin, new { model = "fake-image", prompt = "long one", steps = 1000 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageStartsWith(admin, taskId, "denoise")));
        Assert.Contains(_brain.Scheduler.Snapshot.Instances, i => i.Leases == 1);

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync($"/api/tasks/{taskId}/cancel", null)).StatusCode);

        var cancelled = await ImageBrain.WaitAsync(admin, id, "Cancelled");
        Assert.Empty(ImageBrain.MediaIds(cancelled));
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task AnEngineFailureFailsTheGenerationWithItsError()
    {
        using var admin = await Factory.AdminAsync();

        var started = await ImageBrain.StartAsync(admin, new { prompt = "FAIL please" });
        var failed = await ImageBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), "Failed");

        Assert.Contains("out of memory", failed.GetProperty("error").GetString());
        Assert.NotEqual(JsonValueKind.Null, failed.GetProperty("endedAt").ValueKind);
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failed.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Failed", task.GetProperty("state").GetString());
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(Directory.GetFileSystemEntries(_brain.ScratchDir));
    }

    [Fact]
    public async Task BadRequestsAreRefusedBeforeAnyTaskExists()
    {
        using var admin = await Factory.AdminAsync();
        var video = await VideoBrain.ImportAsync(admin, VideoBrain.Fixture);
        var picture = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync());

        async Task<HttpStatusCode> Post(object body) => (await admin.PostAsJsonAsync("/api/image/generations", body)).StatusCode;

        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = " " }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { model = "nope", prompt = "x" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", count = 99 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", width = 100000 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", steps = 100000 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", strength = 2 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", seed = -1 }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", references = new[] { new { mediaId = picture, role = "boss" } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", references = new[] { new { mediaId = picture, role = "edit" }, new { mediaId = picture, role = "edit" } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", references = new[] { new { mediaId = video, role = "subject" } } }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { prompt = "x", references = new[] { new { mediaId = Guid.NewGuid(), role = "edit" } } }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { prompt = "x", loras = new[] { new { loraId = Guid.NewGuid(), weight = 1 } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { prompt = "x", loras = new[] { new { loraId = Guid.NewGuid(), weight = 40 } } }));
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/image/generations") ?? [new JsonElement()]);
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/tasks") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task ReferencesStrengthAndLorasReachTheEngineAsValuesAndFilePaths()
    {
        using var admin = await Factory.AdminAsync();
        var source = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync("source.png"));
        var earlier = ImageBrain.MediaIds(await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "an earlier image" })).GetProperty("id").GetGuid()))[0];
        var loraPath = Path.Combine(Directory.CreateTempSubdirectory("sia-lora-").FullName, "qwen-style.safetensors");
        await File.WriteAllBytesAsync(loraPath, new byte[64]);
        var lora = (await VideoBrain.Json(await admin.PostAsJsonAsync("/api/loras/import", new { name = "style", baseModel = "fake-image", path = loraPath }), HttpStatusCode.Created))
            .GetProperty("lora").GetProperty("id").GetGuid();

        var started = await ImageBrain.StartAsync(admin, new
        {
            prompt = "refs",
            negativePrompt = "blurry",
            references = new[] { new { mediaId = source, role = "edit" }, new { mediaId = earlier, role = "subject" } },
            strength = 0.5,
            guidance = 3.5,
            loras = new[] { new { loraId = lora, weight = 0.8 } },
        });
        var done = await ImageBrain.WaitAsync(admin, started.GetProperty("id").GetGuid());

        Assert.Equal(source, done.GetProperty("params").GetProperty("references")[0].GetProperty("mediaId").GetGuid());
        var echo = await ImageBrain.EchoAsync(admin, ImageBrain.MediaIds(done)[0]);
        Assert.Equal("blurry", echo.GetProperty("negative_prompt").GetString());
        Assert.Equal(0.5, echo.GetProperty("strength").GetDouble(), 3);
        Assert.Equal(3.5, echo.GetProperty("guidance").GetDouble(), 3);
        var references = echo.GetProperty("references").EnumerateArray().ToList();
        Assert.Equal(["edit", "subject"], references.Select(r => r.GetProperty("Role").GetString()));
        Assert.All(references, r => Assert.True(File.Exists(r.GetProperty("Path").GetString())));
        var sent = Assert.Single(echo.GetProperty("loras").EnumerateArray());
        Assert.Equal(loraPath, sent.GetProperty("Path").GetString());
        Assert.Equal(0.8, sent.GetProperty("Weight").GetDouble(), 3);
    }

    [Fact]
    public async Task GenerationsAreListedNewestFirstWithFiltersAndPaging()
    {
        using var admin = await Factory.AdminAsync();
        var one = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "one" })).GetProperty("id").GetGuid());
        await Task.Delay(5);
        var two = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "two" })).GetProperty("id").GetGuid());
        await Task.Delay(5);
        await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "FAIL" })).GetProperty("id").GetGuid(), "Failed");

        async Task<JsonElement[]> List(string query) => await admin.GetFromJsonAsync<JsonElement[]>("/api/image/generations" + query) ?? [];

        var all = await List("");
        Assert.Equal(3, all.Length);
        Assert.Equal(["FAIL", "two", "one"], all.Select(g => g.GetProperty("params").GetProperty("prompt").GetString()));
        Assert.Equal(["two", "one"], (await List("?state=succeeded")).Select(g => g.GetProperty("params").GetProperty("prompt").GetString()));
        Assert.Single(await List("?state=Failed"));
        Assert.Equal(3, (await List("?model=fake-image")).Length);
        Assert.Empty(await List("?model=other"));
        Assert.Single(await List("?limit=1"));
        Assert.Equal(two.GetProperty("id").GetGuid(), Assert.Single(await List("?limit=1&offset=1")).GetProperty("id").GetGuid());
        Assert.Equal(3, (await List("?limit=100000")).Length);
        Assert.Equal(HttpStatusCode.BadRequest, await StatusOf(admin, "/api/image/generations?state=weird"));
        Assert.Equal(one.GetProperty("id").GetGuid(), (await admin.GetFromJsonAsync<JsonElement>($"/api/image/generations/{one.GetProperty("id").GetGuid()}")).GetProperty("id").GetGuid());
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/image/generations/{Guid.NewGuid()}"));
    }

    [Fact]
    public async Task DeletingAGenerationRemovesItsImagesFromTheLibraryUnlessAVideoUsesOne()
    {
        using var admin = await Factory.AdminAsync();
        var generation = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "to keep", count = 2 })).GetProperty("id").GetGuid());
        var id = generation.GetProperty("id").GetGuid();
        var ids = ImageBrain.MediaIds(generation);

        // the library refuses to delete an image that belongs to a generation
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{ids[0]}")).StatusCode);

        // a video that uses one of the images protects the whole generation
        var clip = await VideoBrain.StartAsync(admin, new { model = "fake-video", prompt = "from the picture", firstFrameMediaId = ids[1] });
        var clipId = clip.GetProperty("id").GetGuid();
        await VideoBrain.WaitAsync(admin, clipId);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/image/generations/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/image/generations/{id}/images/{ids[1]}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/image/generations/{id}"));
        foreach (var m in ids)
        {
            Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{m}"));
        }

        // once the video is gone, the generation and its images are deleted
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/video/sequences/{clipId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/image/generations/{id}"));
        foreach (var m in ids)
        {
            Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{m}"));
        }

        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/image/generations/{id}")).StatusCode);
    }

    [Fact]
    public async Task OneImageCanBeRemovedAndTheRecordGoesWithTheLastOne()
    {
        using var admin = await Factory.AdminAsync();
        var generation = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "two images", count = 2 })).GetProperty("id").GetGuid());
        var id = generation.GetProperty("id").GetGuid();
        var ids = ImageBrain.MediaIds(generation);

        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/image/generations/{id}/images/{Guid.NewGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{id}/images/{ids[0]}")).StatusCode);

        Assert.Equal([ids[1]], ImageBrain.MediaIds(await ImageBrain.GetAsync(admin, id)));
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{ids[0]}"));
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{ids[1]}"));
        // an image that was already removed is not found again
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/image/generations/{id}/images/{ids[0]}")).StatusCode);

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{id}/images/{ids[1]}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/image/generations/{id}"));
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{ids[1]}"));
    }

    [Fact]
    public async Task DeletingARunningGenerationCancelsItAndDropsTheImagesAlreadyMade()
    {
        using var admin = await Factory.AdminAsync();
        var started = await ImageBrain.StartAsync(admin, new { prompt = "HOLD on", count = 3, steps = 1 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Guid first = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            var ids = ImageBrain.MediaIds(await ImageBrain.GetAsync(admin, id));
            first = ids.Length == 1 ? ids[0] : default;
            return ids.Length == 1;
        }));

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{id}")).StatusCode);

        Assert.Equal("Cancelled", (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("state").GetString());
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/image/generations/{id}"));
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{first}"));
        Assert.True(await _brain.WaitUntilLeasesAreFreeAsync());
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task TwoGenerationsThatMadeTheSameBytesShareTheLibraryFile()
    {
        using var admin = await Factory.AdminAsync();
        var body = new { prompt = "twins", seed = 3 };
        var a = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, body)).GetProperty("id").GetGuid());
        var b = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, body)).GetProperty("id").GetGuid());
        var shared = Assert.Single(ImageBrain.MediaIds(a));
        Assert.Equal(shared, Assert.Single(ImageBrain.MediaIds(b)));

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{a.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{shared}"));
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{b.GetProperty("id").GetGuid()}/images/{shared}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(admin, $"/api/media/{shared}"));
    }

    [Fact]
    public async Task AReferenceImageCannotBeDeletedFromTheLibraryWhileAGenerationUsesIt()
    {
        using var admin = await Factory.AdminAsync();
        var source = await VideoBrain.ImportAsync(admin, await ImageBrain.TempPngAsync("source.png"));
        var done = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "edit it", references = new[] { new { mediaId = source, role = "edit" } } })).GetProperty("id").GetGuid());

        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{source}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/image/generations/{done.GetProperty("id").GetGuid()}")).StatusCode);
        // the reference is the caller's file: it stays, and is free again
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{source}"));
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{source}")).StatusCode);
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersWork()
    {
        using var admin = await Factory.AdminAsync();
        using var bob = await _brain.UserAsync(admin, "bob");
        var generation = await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "private" })).GetProperty("id").GetGuid());
        var id = generation.GetProperty("id").GetGuid();
        var mediaId = ImageBrain.MediaIds(generation)[0];

        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/image/generations") ?? [new JsonElement()]);
        Assert.Empty(await bob.GetFromJsonAsync<JsonElement[]>("/api/media") ?? [new JsonElement()]);
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(bob, $"/api/image/generations/{id}"));
        Assert.Equal(HttpStatusCode.NotFound, await StatusOf(bob, $"/api/media/{mediaId}"));
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/image/generations/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/image/generations/{id}/images/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.DeleteAsync($"/api/media/{mediaId}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await bob.PostAsJsonAsync("/api/image/generations", new { prompt = "x", references = new[] { new { mediaId, role = "edit" } } })).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/image/generations/{id}"));
        Assert.Equal(HttpStatusCode.OK, await StatusOf(admin, $"/api/media/{mediaId}"));

        // the same prompt in two accounts: two generations, two library rows
        var bobs = await ImageBrain.WaitAsync(bob, (await ImageBrain.StartAsync(bob, new { prompt = "private" })).GetProperty("id").GetGuid());
        Assert.Single(await bob.GetFromJsonAsync<JsonElement[]>("/api/image/generations") ?? []);
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/image/generations") ?? []);
        Assert.NotEqual(mediaId, ImageBrain.MediaIds(bobs)[0]);
    }

    [Fact]
    public async Task ModelsComeFromTheManifestsAndFromTheRunningEngine()
    {
        using var admin = await Factory.AdminAsync();

        var model = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/image/models") ?? []);
        Assert.Equal("fake-image", model.GetProperty("id").GetString());
        Assert.Equal("fake-image", model.GetProperty("engineId").GetString());
        Assert.Equal(JsonValueKind.Null, model.GetProperty("imageToImage").ValueKind);
        Assert.Equal(JsonValueKind.Null, model.GetProperty("maxCount").ValueKind);

        await ImageBrain.WaitAsync(admin, (await ImageBrain.StartAsync(admin, new { prompt = "warm up" })).GetProperty("id").GetGuid());
        await _brain.WaitUntilLeasesAreFreeAsync();

        var after = Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/image/models") ?? []);
        Assert.True(after.GetProperty("imageToImage").GetBoolean());
        Assert.True(after.GetProperty("loras").GetBoolean());
        Assert.Equal(4, after.GetProperty("maxCount").GetInt32());
        // the engine said how many images a call can make
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/image/generations", new { prompt = "x", count = 5 })).StatusCode);
    }

    [Fact]
    public async Task OnlyAKeyWithTheImageScopeReachesTheApi()
    {
        using var admin = await Factory.AdminAsync();
        using var painter = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "image"));
        using var video = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "video"));
        using var llm = Factory.KeyClient(await Factory.CreateKeyAsync(admin, "llm", "audio", "mcp"));
        using var anonymous = Factory.CreateClient();

        foreach (var url in new[] { "/api/image/generations", "/api/image/models" })
        {
            Assert.Equal(HttpStatusCode.OK, await StatusOf(painter, url));
            Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(video, url));
            Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(llm, url));
            Assert.Equal(HttpStatusCode.Unauthorized, await StatusOf(anonymous, url));
        }

        // the shared library and LoRA store serve both modules, and nobody else
        foreach (var url in new[] { "/api/media", "/api/loras" })
        {
            Assert.Equal(HttpStatusCode.OK, await StatusOf(painter, url));
            Assert.Equal(HttpStatusCode.OK, await StatusOf(video, url));
            Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(llm, url));
        }

        // and the image key cannot reach the video API
        Assert.Equal(HttpStatusCode.Forbidden, await StatusOf(painter, "/api/video/sequences"));
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/api/image/generations", new { prompt = "x" })).StatusCode);
        Assert.Equal(HttpStatusCode.OK, await StatusOf(painter, "/api/test/image"));
        // the key works end to end
        var started = await ImageBrain.StartAsync(painter, new { prompt = "from a key" });
        await ImageBrain.WaitAsync(painter, started.GetProperty("id").GetGuid());
    }

    [Fact]
    public async Task ARegularConsoleUserHasTheImageScope()
    {
        using var admin = await Factory.AdminAsync();
        using var bob = await _brain.UserAsync(admin, "bob");

        var done = await ImageBrain.WaitAsync(bob, (await ImageBrain.StartAsync(bob, new { prompt = "bob's picture" })).GetProperty("id").GetGuid());

        Assert.Equal(HttpStatusCode.OK, await StatusOf(bob, $"/api/media/{ImageBrain.MediaIds(done)[0]}"));
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/image/generations") ?? [new JsonElement()]);
    }

    [Fact]
    public async Task AGenerationLeftRunningByARestartIsFailed()
    {
        using var admin = await Factory.AdminAsync();
        var started = await ImageBrain.StartAsync(admin, new { prompt = "long", steps = 1000 });
        var id = started.GetProperty("id").GetGuid();
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await BrainFactory.WaitUntil(() => StageStartsWith(admin, taskId, "denoise")));

        // what the module does at the next start; the core fails the unfinished tasks the same way
        var hosted = Factory.Services.GetServices<IHostedService>().Single(s => s.GetType().FullName!.Contains("ImageModule", StringComparison.Ordinal));
        await hosted.StartAsync(default);

        var failed = await ImageBrain.GetAsync(admin, id);
        Assert.Equal("Failed", failed.GetProperty("state").GetString());
        Assert.Equal("interrupted by restart", failed.GetProperty("error").GetString());
        await admin.PostAsync($"/api/tasks/{taskId}/cancel", null);
    }
}
