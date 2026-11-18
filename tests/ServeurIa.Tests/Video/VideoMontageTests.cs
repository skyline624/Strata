using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ServeurIa.Modules.Video;

namespace ServeurIa.Tests.Video;

/// <summary>Montages and contact sheets: real ffmpeg on clips made for the test. Skipped when ffmpeg is not installed.</summary>
public sealed class VideoMontageTests : IDisposable
{
    private readonly VideoBrain _brain = new();
    private readonly string _dir = Directory.CreateTempSubdirectory("sia-montage-").FullName;

    public void Dispose()
    {
        _brain.Dispose();
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
            // Best effort.
        }
    }

    private async Task<Guid> ClipAsync(HttpClient client, string name, double seconds, int width, int height, bool audio = true)
    {
        var path = Path.Combine(_dir, name);
        await VideoBrain.MakeClipAsync(path, seconds, width, height, audio);
        return await VideoBrain.ImportAsync(client, path);
    }

    /// <summary>Downloads a library file and probes it.</summary>
    private async Task<JsonElement> ProbeMediaAsync(HttpClient client, Guid mediaId)
    {
        var path = Path.Combine(_dir, $"{mediaId:N}.mp4");
        await File.WriteAllBytesAsync(path, await client.GetByteArrayAsync($"/api/media/{mediaId}"));
        return await VideoBrain.ProbeAsync(path);
    }

    private static JsonElement Stream(JsonElement probe, string type) =>
        probe.GetProperty("streams").EnumerateArray().First(s => s.GetProperty("codec_type").GetString() == type);

    private static double Duration(JsonElement probe) => double.Parse(probe.GetProperty("format").GetProperty("duration").GetString()!, System.Globalization.CultureInfo.InvariantCulture);

    [FfmpegFact]
    public async Task ClipsOfAnySizeAreFadedTogetherWithMusicIn720p()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var a = await ClipAsync(admin, "a.mp4", 3, 320, 180);
        var b = await ClipAsync(admin, "b.mp4", 2, 160, 160, audio: false);
        var tone = Path.Combine(_dir, "music.wav");
        await VideoBrain.MakeToneAsync(tone, 10);
        var music = await VideoBrain.ImportAsync(admin, tone);

        var started = await VideoBrain.Json(
            await admin.PostAsJsonAsync("/api/video/montages", new
            {
                name = "demo",
                items = new object[] { new { mediaId = a, transition = "cut", transitionSeconds = 0 }, new { mediaId = b, transition = "fade", transitionSeconds = 0.5 } },
                musicMediaId = music,
                profile = "720p",
            }),
            HttpStatusCode.Accepted);
        Assert.Equal("Queued", started.GetProperty("state").GetString());
        var done = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), kind: "montages");

        var probe = await ProbeMediaAsync(admin, done.GetProperty("mediaId").GetGuid());
        var video = Stream(probe, "video");
        Assert.Equal((1280, 720), (video.GetProperty("width").GetInt32(), video.GetProperty("height").GetInt32()));
        Assert.Equal("h264", video.GetProperty("codec_name").GetString());
        Assert.Equal("aac", Stream(probe, "audio").GetProperty("codec_name").GetString());
        // 3 s then 2 s with a half-second overlap
        Assert.InRange(Duration(probe), 4.3, 4.9);
        // no engine was used: a montage is CPU only
        Assert.Empty(_brain.Scheduler.Snapshot.Instances);
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{done.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("video", task.GetProperty("module").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());

        // the clips and the music are in use now
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{a}")).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{music}")).StatusCode);
        Assert.Single(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/montages") ?? []);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/video/montages/{done.GetProperty("id").GetGuid()}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{a}")).StatusCode);
    }

    [FfmpegFact]
    public async Task CutsAndFadesMixAndSequencesCanBeClips()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var sequence = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "generated" })).GetProperty("id").GetGuid());
        var a = await ClipAsync(admin, "a.mp4", 2, 192, 108);
        var b = await ClipAsync(admin, "b.mp4", 2, 108, 192);

        var started = await VideoBrain.Json(
            await admin.PostAsJsonAsync("/api/video/montages", new
            {
                items = new object[]
                {
                    new { sequenceId = sequence.GetProperty("id").GetGuid() },
                    new { mediaId = a, transition = "cut" },
                    new { mediaId = b, transition = "fade", transitionSeconds = 0.5 },
                    new { mediaId = a, transition = "fade", transitionSeconds = 0.5 },
                },
                profile = "1080p",
            }),
            HttpStatusCode.Accepted);
        var done = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), kind: "montages");

        var probe = await ProbeMediaAsync(admin, done.GetProperty("mediaId").GetGuid());
        var video = Stream(probe, "video");
        Assert.Equal((1920, 1080), (video.GetProperty("width").GetInt32(), video.GetProperty("height").GetInt32()));
        // 1 s (fixture) + 2 s + 2 s + 2 s, minus two fades of half a second
        Assert.InRange(Duration(probe), 5.7, 6.3);
        Assert.Equal("aac", Stream(probe, "audio").GetProperty("codec_name").GetString());
    }

    [FfmpegFact]
    public async Task ASingleClipIsReencodedAndABrokenMontageFailsWithItsError()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var a = await ClipAsync(admin, "a.mp4", 1, 128, 72);

        var single = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/video/montages", new { items = new[] { new { mediaId = a } } }), HttpStatusCode.Accepted);
        var done = await VideoBrain.WaitAsync(admin, single.GetProperty("id").GetGuid(), kind: "montages");
        Assert.Equal("720p", done.GetProperty("profile").GetString());
        Assert.InRange(Duration(await ProbeMediaAsync(admin, done.GetProperty("mediaId").GetGuid())), 0.8, 1.3);

        // the file of a clip vanished from the disk after the montage was accepted
        var other = await ClipAsync(admin, "b.mp4", 1, 64, 64);
        var info = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{other}/info");
        var sha = info.GetProperty("sha256").GetString()!;
        File.Delete(Path.Combine(_brain.Factory.DataDir, "media", "library", sha[..2], sha + ".mp4"));
        var broken = await VideoBrain.Json(await admin.PostAsJsonAsync("/api/video/montages", new { items = new[] { new { mediaId = other } } }), HttpStatusCode.Accepted);
        var failed = await VideoBrain.WaitAsync(admin, broken.GetProperty("id").GetGuid(), "Failed", "montages");
        Assert.Contains("gone", failed.GetProperty("error").GetString());
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{failed.GetProperty("taskId").GetGuid()}");
        Assert.Equal("Failed", task.GetProperty("state").GetString());
    }

    [FfmpegFact]
    public async Task CancellingAMontageStopsFfmpeg()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var a = await ClipAsync(admin, "long.mp4", 60, 1280, 720);
        var started = await VideoBrain.Json(
            await admin.PostAsJsonAsync("/api/video/montages", new { items = new[] { new { mediaId = a }, new { mediaId = a } }, profile = "1080p" }),
            HttpStatusCode.Accepted);
        var taskId = started.GetProperty("taskId").GetGuid();
        Assert.True(await ServeurIa.Tests.Brain.BrainFactory.WaitUntil(async () => (await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}")).GetProperty("stage").GetString() is "encode"));

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync($"/api/tasks/{taskId}/cancel", null)).StatusCode);

        var cancelled = await VideoBrain.WaitAsync(admin, started.GetProperty("id").GetGuid(), "Cancelled", "montages");
        Assert.Equal(JsonValueKind.Null, cancelled.GetProperty("mediaId").ValueKind);
        Assert.True(await ServeurIa.Tests.Brain.BrainFactory.WaitUntil(() => Task.FromResult(Directory.GetFiles(Path.Combine(_brain.Factory.DataDir, "media", "library", "tmp")).Length == 0)));
    }

    [Fact]
    public async Task MontagesAreValidatedBeforeTheyStart()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var clip = await VideoBrain.ImportAsync(admin, VideoBrain.Fixture);
        var failed = await VideoBrain.WaitAsync(admin, (await VideoBrain.StartAsync(admin, new { prompt = "FAIL" })).GetProperty("id").GetGuid(), "Failed");
        var tone = Path.Combine(_dir, "t.png");
        await File.WriteAllBytesAsync(tone, Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="));
        var image = await VideoBrain.ImportAsync(admin, tone);

        async Task<HttpStatusCode> Post(object body) => (await admin.PostAsJsonAsync("/api/video/montages", body)).StatusCode;

        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = Array.Empty<object>() }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { name = "no items" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip } }, profile = "4k" }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip, transition = "wipe" } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip, transitionSeconds = 99 } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip, transition = "fade", transitionSeconds = 0 } } }));
        Assert.Equal(HttpStatusCode.Accepted, await Post(new { items = new[] { new { mediaId = clip, transition = "cut", transitionSeconds = 0 } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip, sequenceId = Guid.NewGuid() } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = image } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = new[] { new { mediaId = clip } }, musicMediaId = image }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { items = new[] { new { mediaId = Guid.NewGuid() } } }));
        Assert.Equal(HttpStatusCode.NotFound, await Post(new { items = new[] { new { sequenceId = Guid.NewGuid() } } }));
        Assert.Equal(HttpStatusCode.Conflict, await Post(new { items = new[] { new { sequenceId = failed.GetProperty("id").GetGuid() } } }));
        Assert.Equal(HttpStatusCode.BadRequest, await Post(new { items = Enumerable.Repeat(new { mediaId = clip }, MontageService.MaxItems + 1) }));
        Assert.Empty(await admin.GetFromJsonAsync<JsonElement[]>("/api/video/montages") ?? [new JsonElement()]);
    }

    [Fact]
    public void TheFilterGraphChainsCutsAndFadesThroughOneOutput()
    {
        var clips = new List<MontageClip>
        {
            new("a.mp4", 4, true, 24, "cut", 1),
            new("b.mp4", 3, false, 25, "fade", 1),
            new("c.mp4", 2, true, 24, "cut", 1),
        };

        var args = MontageService.BuildArgs(clips, "music.wav", "1080p", "out.mp4");
        var graph = args[args.ToList().IndexOf("-filter_complex") + 1];

        Assert.Equal(["-i", "a.mp4", "-i", "b.mp4", "-i", "c.mp4", "-i", "music.wav"], args.Take(8));
        Assert.Contains("scale=1920:1080", graph);
        Assert.Contains("anullsrc", graph);
        Assert.Contains("[v0][v1]xfade=transition=fade:duration=1:offset=3[vx1]", graph);
        Assert.Contains("[a0][a1]acrossfade=d=1[ax1]", graph);
        Assert.Contains("[vy1][ax1][v2][a2]concat=n=2:v=1:a=1[vx2][ax2]", graph);
        Assert.Contains("amix=inputs=2", graph);
        Assert.Equal("out.mp4", args[^1]);
        // 4 + 3 - 1 + 2
        Assert.Equal(8, MontageService.TotalSeconds(clips));
        // a single clip is not chained
        Assert.DoesNotContain("concat", MontageService.BuildArgs([clips[0]], null, "720p", "o.mp4").Single(a => a.Contains("scale=", StringComparison.Ordinal)));
    }

    [FfmpegFact]
    public async Task TheContactSheetIsAGridOfFramesAndIsCached()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var id = await ClipAsync(admin, "sheet.mp4", 6, 320, 180);

        var first = await admin.GetAsync($"/api/media/{id}/sheet");
        Assert.Equal(HttpStatusCode.OK, first.StatusCode);
        Assert.Equal("image/jpeg", first.Content.Headers.ContentType?.MediaType);
        var bytes = await first.Content.ReadAsByteArrayAsync();
        var path = Path.Combine(_dir, "sheet.jpg");
        await File.WriteAllBytesAsync(path, bytes);
        var picture = (await VideoBrain.ProbeAsync(path)).GetProperty("streams")[0];
        // 4 x 3 frames of 320 pixels
        Assert.Equal(1280, picture.GetProperty("width").GetInt32());
        Assert.Equal(3 * 180, picture.GetProperty("height").GetInt32());

        // cached next to the video, and served as is
        var sha = (await admin.GetFromJsonAsync<JsonElement>($"/api/media/{id}/info")).GetProperty("sha256").GetString()!;
        var cached = Path.Combine(_brain.Factory.DataDir, "media", "library", sha[..2], sha + ".sheet.jpg");
        Assert.True(File.Exists(cached));
        var stamp = File.GetLastWriteTimeUtc(cached);
        Assert.Equal(bytes, await admin.GetByteArrayAsync($"/api/media/{id}/sheet"));
        Assert.Equal(stamp, File.GetLastWriteTimeUtc(cached));

        // an image or an audio file has no sheet
        var tone = Path.Combine(_dir, "t.wav");
        await VideoBrain.MakeToneAsync(tone, 1);
        var audio = await VideoBrain.ImportAsync(admin, tone);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/media/{audio}/sheet")).StatusCode);
    }
}
