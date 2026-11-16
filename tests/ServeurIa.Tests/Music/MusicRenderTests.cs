using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Video;
using SkiaSharp;

namespace ServeurIa.Tests.Music;

/// <summary>Assembly, video and thumbnail with the real ffmpeg on tiny generated files. Skipped when ffmpeg is not installed.</summary>
public sealed class MusicRenderTests : IDisposable
{
    private readonly MusicBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private static string Url(Guid playlist, string path = "") => $"/api/music/playlists/{playlist}{path}";

    [FfmpegFact]
    public async Task TheChaptersOfAFadedWavAssemblyAreExact()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, tracks, _) = await _brain.PlaylistOfTonesAsync(admin, "faded", "wav", ("Alpha", 4, 300), ("Beta", 5, 400), ("Gamma", 6, 500), ("Left out", 3, 600));
        // the last track has no retained take: it is left out
        await MusicBrain.PutAsync(admin, Url(id, $"/tracks/{tracks[3]}/retained"), new { mediaId = (Guid?)null });
        await MusicBrain.PatchAsync(admin, Url(id, $"/tracks/{tracks[1]}"), new { title = "  Beta \n  two " });

        var started = await MusicBrain.PostAsync(admin, Url(id, "/assemble"), new { format = "wav", fadeSeconds = 1 }, HttpStatusCode.Accepted);
        Assert.Equal("Queued", started.GetProperty("assembly").GetProperty("job").GetProperty("state").GetString());
        var taskId = started.GetProperty("assembly").GetProperty("job").GetProperty("taskId").GetGuid();
        var done = await MusicBrain.WaitAsync(admin, id, "assembly");

        Assert.Equal("00:00 Alpha\n00:03 Beta two\n00:07 Gamma", done.GetProperty("chaptersText").GetString());
        Assert.Equal("assembled", done.GetProperty("state").GetString());
        Assert.Equal("wav", done.GetProperty("assembly").GetProperty("format").GetString());
        var media = done.GetProperty("assembly").GetProperty("mediaId").GetGuid();
        var probe = await _brain.ProbeMediaAsync(admin, media, ".wav");
        Assert.Equal("pcm_s16le", MusicBrain.Stream(probe, "audio").GetProperty("codec_name").GetString());
        Assert.Equal("48000", MusicBrain.Stream(probe, "audio").GetProperty("sample_rate").GetString());
        // 4 + 5 + 6 seconds, minus two fades of one second
        Assert.InRange(MusicBrain.Duration(probe), 12.95, 13.05);
        var info = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{media}/info");
        Assert.Equal("audio", info.GetProperty("kind").GetString());
        Assert.Equal("faded.wav", info.GetProperty("originalName").GetString());

        // the task: a Batch task of the music module with its stages and its result
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{taskId}");
        Assert.Equal("Succeeded", task.GetProperty("state").GetString());
        Assert.Equal("music", task.GetProperty("module").GetString());
        Assert.Equal("assembly", task.GetProperty("kind").GetString());
        Assert.Equal("Batch", task.GetProperty("priority").GetString());
        Assert.Equal(100, task.GetProperty("progressDone").GetInt64());
        Assert.Equal("done", task.GetProperty("stage").GetString());
        var result = JsonDocument.Parse(task.GetProperty("resultJson").GetString()!).RootElement;
        Assert.Equal(media, result.GetProperty("mediaId").GetGuid());
        Assert.Equal(new[] { 0.0, 3.0, 7.0 }, result.GetProperty("chapters").EnumerateArray().Select(c => c.GetProperty("startSeconds").GetDouble()));
        Assert.Equal(new[] { "00:00", "00:03", "00:07" }, result.GetProperty("chapters").EnumerateArray().Select(c => c.GetProperty("timestamp").GetString()));
        Assert.Equal(tracks[3], Assert.Single(result.GetProperty("omittedTrackIds").EnumerateArray()).GetGuid());
        // CPU only: no engine was started
        Assert.Empty(_brain.Scheduler.Snapshot.Instances);

        // the assembled audio is protected, and so are the takes of a playlist that is deleted afterwards
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{media}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync(Url(id))).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/media/{media}")).StatusCode);
    }

    [FfmpegFact]
    public async Task AnMp3AssemblyWithoutFadeIsEndToEndAt320AndAFadeLongerThanHalfATrackIsRefused()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, _, _) = await _brain.PlaylistOfTonesAsync(admin, "hard cut", "mp3", ("Short", 2, 300), ("Long", 3.5, 400));

        var refused = await admin.PostAsJsonAsync(Url(id, "/assemble"), new { fadeSeconds = 1.5 });
        Assert.Equal(HttpStatusCode.BadRequest, refused.StatusCode);
        Assert.Contains("half", (await refused.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("title").GetString(), StringComparison.Ordinal);
        Assert.Equal(JsonValueKind.Null, (await MusicBrain.GetAsync(admin, id)).GetProperty("assembly").GetProperty("job").GetProperty("state").ValueKind);

        await MusicBrain.PostAsync(admin, Url(id, "/assemble"), null, HttpStatusCode.Accepted);
        var done = await MusicBrain.WaitAsync(admin, id, "assembly");

        Assert.Equal("00:00 Short\n00:02 Long", done.GetProperty("chaptersText").GetString());
        var probe = await _brain.ProbeMediaAsync(admin, done.GetProperty("assembly").GetProperty("mediaId").GetGuid(), ".mp3");
        var audio = MusicBrain.Stream(probe, "audio");
        Assert.Equal("mp3", audio.GetProperty("codec_name").GetString());
        Assert.Equal("320000", audio.GetProperty("bit_rate").GetString());
        Assert.InRange(MusicBrain.Duration(probe), 5.4, 5.7);

        // assembling again with a fade replaces the audio and the chapters, and the fade is kept as the playlist setting
        var first = await MusicBrain.PostAsync(admin, Url(id, "/assemble"), new { fadeSeconds = 1 }, HttpStatusCode.Accepted);
        Assert.Equal(1, first.GetProperty("assembly").GetProperty("fadeSeconds").GetDouble());
        var again = await MusicBrain.WaitAsync(admin, id, "assembly");
        Assert.Equal("00:00 Short\n00:01 Long", again.GetProperty("chaptersText").GetString());
        Assert.NotEqual(done.GetProperty("assembly").GetProperty("mediaId").GetGuid(), again.GetProperty("assembly").GetProperty("mediaId").GetGuid());
    }

    [FfmpegFact]
    public async Task TheVideoIs1080p30WithTheAudioOverAnImageOrALoopedClip()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var (id, _, _) = await _brain.PlaylistOfTonesAsync(admin, "video", "wav", ("Only", 3, 300));

        // the video needs the audio and a background first
        await MusicBrain.PostAsync(admin, Url(id, "/video"), null, HttpStatusCode.Conflict);
        await MusicBrain.PostAsync(admin, Url(id, "/assemble"), new { format = "wav" }, HttpStatusCode.Accepted);
        await MusicBrain.WaitAsync(admin, id, "assembly");
        await MusicBrain.PostAsync(admin, Url(id, "/video"), null, HttpStatusCode.Conflict);

        // a still image
        var image = await MusicBrain.LibraryAsync(admin, await _brain.PictureAsync("bg.png", 200, 300));
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = image });
        await MusicBrain.PostAsync(admin, Url(id, "/video"), new { loopMode = "spin" }, HttpStatusCode.BadRequest);
        var started = await MusicBrain.PostAsync(admin, Url(id, "/video"), new { loopMode = "plain" }, HttpStatusCode.Accepted);
        Assert.Equal("Queued", started.GetProperty("publication").GetProperty("video").GetProperty("state").GetString());
        var done = await MusicBrain.WaitAsync(admin, id, "video");
        var video = done.GetProperty("publication").GetProperty("videoMediaId").GetGuid();
        var probe = await _brain.ProbeMediaAsync(admin, video, ".mp4");
        var picture = MusicBrain.Stream(probe, "video");
        Assert.Equal((1920, 1080), (picture.GetProperty("width").GetInt32(), picture.GetProperty("height").GetInt32()));
        Assert.Equal("h264", picture.GetProperty("codec_name").GetString());
        Assert.Equal("30/1", picture.GetProperty("r_frame_rate").GetString());
        Assert.Equal("aac", MusicBrain.Stream(probe, "audio").GetProperty("codec_name").GetString());
        Assert.InRange(MusicBrain.Duration(probe), 2.9, 3.1);
        Assert.Equal("rendered", done.GetProperty("state").GetString());
        var task = await admin.GetFromJsonAsync<JsonElement>($"/api/tasks/{done.GetProperty("publication").GetProperty("video").GetProperty("taskId").GetGuid()}");
        Assert.Equal("video", task.GetProperty("kind").GetString());
        Assert.Equal("done", task.GetProperty("stage").GetString());
        Assert.Empty(_brain.Scheduler.Snapshot.Instances);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{video}")).StatusCode);

        // a short clip, in each loop mode: the picture is the loop copied under the audio
        var clip = await MusicBrain.LibraryAsync(admin, await _brain.ClipAsync("bg.mp4", 1.2, 160, 90));
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = clip });
        var fadeTooLong = await admin.PostAsJsonAsync(Url(id, "/video"), new { loopMode = "xfade", loopFadeSeconds = 1 });
        Assert.Equal(HttpStatusCode.BadRequest, fadeTooLong.StatusCode);
        foreach (var (mode, fade) in new[] { ("xfade", 0.5), ("pingpong", 1.0), ("plain", 1.0) })
        {
            var previous = (await MusicBrain.GetAsync(admin, id)).GetProperty("publication").GetProperty("videoMediaId").GetGuid();
            await MusicBrain.PostAsync(admin, Url(id, "/video"), new { loopMode = mode, loopFadeSeconds = fade }, HttpStatusCode.Accepted);
            var rendered = await MusicBrain.WaitAsync(admin, id, "video");
            Assert.Equal(mode, rendered.GetProperty("publication").GetProperty("loopMode").GetString());
            var mediaId = rendered.GetProperty("publication").GetProperty("videoMediaId").GetGuid();
            Assert.NotEqual(previous, mediaId);
            var clipProbe = await _brain.ProbeMediaAsync(admin, mediaId, ".mp4");
            Assert.Equal(1920, MusicBrain.Stream(clipProbe, "video").GetProperty("width").GetInt32());
            Assert.InRange(MusicBrain.Duration(clipProbe), 2.9, 3.1);
        }
    }

    [FfmpegFact]
    public async Task TheThumbnailIsMadeAtOnceFromTheBackgroundWithTheVideoTitleCutAtThePipe()
    {
        using var admin = await _brain.Factory.AdminAsync();
        var playlist = await MusicBrain.CreateAsync(admin, "Thumbs");
        var id = playlist.GetProperty("id").GetGuid();

        await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), null, HttpStatusCode.Conflict);
        var image = await MusicBrain.LibraryAsync(admin, await _brain.PictureAsync("bg.png", 640, 480));
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = image });
        await MusicBrain.PatchAsync(admin, Url(id), new { videoTitle = "NEON NIGHTS | 1 Hour Synthwave Mix" });

        var made = await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), null);
        var thumbnail = made.GetProperty("publication").GetProperty("thumbnail");
        Assert.Equal("NEON NIGHTS", thumbnail.GetProperty("title").GetString());
        Assert.Equal("1 Hour Synthwave Mix", thumbnail.GetProperty("subtitle").GetString());
        var mediaId = thumbnail.GetProperty("mediaId").GetGuid();
        var info = await admin.GetFromJsonAsync<JsonElement>($"/api/media/{mediaId}/info");
        Assert.Equal("image", info.GetProperty("kind").GetString());
        Assert.Equal((1280, 720), (info.GetProperty("width").GetInt32(), info.GetProperty("height").GetInt32()));
        Assert.InRange(info.GetProperty("bytes").GetInt64(), 5_000, 2_000_000);
        using (var bitmap = SKBitmap.Decode(await admin.GetByteArrayAsync($"/api/media/{mediaId}")))
        {
            Assert.Equal((1280, 720), (bitmap.Width, bitmap.Height));
        }

        // own texts are kept for the next time; a bad request changes nothing
        var own = await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), new { title = "Own title", subtitle = "", color = "#00ffcc", position = "center" });
        Assert.Equal("Own title", own.GetProperty("publication").GetProperty("thumbnail").GetProperty("title").GetString());
        Assert.Equal("center", own.GetProperty("publication").GetProperty("thumbnail").GetProperty("position").GetString());
        await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), new { color = "teal" }, HttpStatusCode.BadRequest);
        await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), new { imageMediaId = Guid.NewGuid() }, HttpStatusCode.NotFound);

        // a video background gives its first frame
        var clip = await MusicBrain.LibraryAsync(admin, await _brain.ClipAsync("bg.mp4", 1, 160, 90));
        await MusicBrain.PutAsync(admin, Url(id, "/background"), new { mediaId = clip });
        var fromClip = await MusicBrain.PostAsync(admin, Url(id, "/thumbnail"), null);
        Assert.NotEqual(mediaId, fromClip.GetProperty("publication").GetProperty("thumbnail").GetProperty("mediaId").GetGuid());
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/media/{fromClip.GetProperty("publication").GetProperty("thumbnail").GetProperty("mediaId").GetGuid()}")).StatusCode);
    }
}
