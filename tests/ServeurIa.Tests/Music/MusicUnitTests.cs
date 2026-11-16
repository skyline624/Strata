using System.Text.Json;
using ServeurIa.Core.Llm;
using ServeurIa.Modules.Music;
using SkiaSharp;

namespace ServeurIa.Tests.Music;

/// <summary>The pure parts of the Music module: chapters, file names, ffmpeg arguments, prompts and answers, the thumbnail layout and picture.</summary>
public sealed class MusicUnitTests
{
    private static JsonElement Json(string text) => JsonDocument.Parse(text).RootElement.Clone();

    [Theory]
    [InlineData(0, "00:00")]
    [InlineData(59.98, "00:59")]
    [InlineData(59.995, "01:00")]
    [InlineData(60, "01:00")]
    [InlineData(125.4, "02:05")]
    [InlineData(3599.9, "59:59")]
    [InlineData(3600, "1:00:00")]
    [InlineData(3725, "1:02:05")]
    [InlineData(-4, "00:00")]
    public void ATimestampCutsTheSecondsAndAddsHoursOnlyFromOneHour(double seconds, string expected) =>
        Assert.Equal(expected, Chapters.Timestamp(seconds));

    [Fact]
    public void ATrackStartsWhereThePreviousOneEndsMinusTheFade()
    {
        Assert.Equal(new double[] { 0, 3, 7 }, Chapters.Starts([4, 5, 6], 1));
        Assert.Equal(new double[] { 0, 4, 9 }, Chapters.Starts([4, 5, 6], 0));
        Assert.Equal(13, Chapters.TotalSeconds([4, 5, 6], 1));
        Assert.Equal(0, Chapters.TotalSeconds([], 1));
        var chapters = new[] { new Chapter(Guid.NewGuid(), 0, "A"), new Chapter(Guid.NewGuid(), 3, "B") };
        Assert.Equal("00:00 A\n00:03 B", Chapters.Text(chapters));
    }

    [Fact]
    public void AFadeMustFitInHalfOfTheShortestTrack()
    {
        Chapters.VerifyFade([4, 5], 2);
        Chapters.VerifyFade([4, 5], 0);
        Chapters.VerifyFade([1], 10);
        var refused = Assert.Throws<MusicException>(() => Chapters.VerifyFade([4, 5], 2.2));
        Assert.Equal(400, refused.Status);
        Assert.Equal("a b", Chapters.OneLine("  a \n b "));
    }

    [Fact]
    public void AFileNameSaysTheRankTheTitleAndWhetherItIsASecondDownload()
    {
        Assert.Equal(new TrackNames.Parsed(1, "VHS Dreams ’88"), TrackNames.Parse("01 - VHS Dreams ’88.mp3"));
        Assert.Equal(new TrackNames.Parsed(null, "Neon Nights"), TrackNames.Parse("Neon Nights (2).mp3"));
        Assert.Equal(new TrackNames.Parsed(7, "07"), TrackNames.Parse("07.mp3"));
        Assert.Equal(new TrackNames.Parsed(3, "Intro"), TrackNames.Parse("3_Intro.wav"));
        Assert.Equal(new TrackNames.Parsed(2024, "Mix"), TrackNames.Parse("2024 Mix.mp3"));
        Assert.Equal(new TrackNames.Parsed(null, "Café - Del Mar"), TrackNames.Parse("Café - Del Mar.mp3"));
        Assert.Equal(TrackNames.Key("cafe del mar"), TrackNames.Key("Café  Del-Mar!"));
        Assert.True(TrackNames.IsDescriptionFile("Titre et description.txt"));
        Assert.True(TrackNames.IsDescriptionFile("titre_et_description.TXT"));
        Assert.False(TrackNames.IsDescriptionFile("notes.txt"));
        Assert.False(TrackNames.IsDescriptionFile("Titre et description.mp3"));
    }

    [Fact]
    public void TheAssemblyJoinsTracksWithAnEqualPowerFadeOrAHardCut()
    {
        string[] tracks = ["a.flac", "b.flac", "c.flac"];

        var faded = PlaylistFfmpeg.AssembleArgs(tracks, "out.mp3", 1, "mp3", "My mix");
        Assert.Equal("[0:a][1:a]acrossfade=d=1:c1=qsin:c2=qsin[x1];[x1][2:a]acrossfade=d=1:c1=qsin:c2=qsin[a]", faded[faded.ToList().IndexOf("-filter_complex") + 1]);
        Assert.Contains("libmp3lame", faded);
        Assert.Contains("320k", faded);
        Assert.Contains("title=My mix", faded);

        var cut = PlaylistFfmpeg.AssembleArgs(tracks, "out.wav", 0, "wav", null);
        Assert.Equal("[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]", cut[cut.ToList().IndexOf("-filter_complex") + 1]);
        Assert.Contains("pcm_s16le", cut);
        Assert.DoesNotContain("-metadata", cut);

        var single = PlaylistFfmpeg.AssembleArgs(["a.flac"], "out.mp3", 5, "mp3", null);
        Assert.Equal("[0:a]anull[a]", single[single.ToList().IndexOf("-filter_complex") + 1]);
    }

    [Fact]
    public void TheLoopIsEncodedOnceWithoutBFramesAndTheVideoCopiesIt()
    {
        Assert.Equal((60, 30), PlaylistFfmpeg.LoopFrames(2, "xfade", 1));
        Assert.Equal((60, 30), PlaylistFfmpeg.LoopFrames(2, "xfade", 1.5));
        Assert.Equal((60, 0), PlaylistFfmpeg.LoopFrames(2, "pingpong", 1));
        Assert.Equal((60, 0), PlaylistFfmpeg.LoopFrames(2, "xfade", 0.03));
        Assert.Equal((1, 0), PlaylistFfmpeg.LoopFrames(0.01, "plain", 1));

        var image = PlaylistFfmpeg.LoopArgs("bg.png", "loop.mp4", true, "xfade", 0, 0);
        Assert.Equal(new[] { "-loop", "1", "-framerate", "30", "-t", "10", "-i", "bg.png" }, image.Take(8));
        Assert.Contains("stillimage", image);
        Assert.Equal("300", image[image.ToList().IndexOf("-g") + 1]);
        Assert.Equal("0", image[image.ToList().IndexOf("-bf") + 1]);
        Assert.DoesNotContain("split", Filter(image), StringComparison.Ordinal);

        var xfade = Filter(PlaylistFfmpeg.LoopArgs("bg.mp4", "loop.mp4", false, "xfade", 60, 30));
        Assert.Contains("[a]trim=start_frame=30,setpts=PTS-STARTPTS[queue]", xfade, StringComparison.Ordinal);
        Assert.Contains("xfade=transition=fade:duration=0.966667:offset=0", xfade, StringComparison.Ordinal);
        Assert.Contains("scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080", xfade, StringComparison.Ordinal);

        var pingPong = Filter(PlaylistFfmpeg.LoopArgs("bg.mp4", "loop.mp4", false, "pingpong", 60, 0));
        Assert.Contains("reverse,trim=start_frame=1:end_frame=59", pingPong, StringComparison.Ordinal);

        var plain = PlaylistFfmpeg.LoopArgs("bg.mp4", "loop.mp4", false, "plain", 60, 0);
        Assert.EndsWith("fps=30[v]", Filter(plain), StringComparison.Ordinal);
        Assert.Equal("60", plain[plain.ToList().IndexOf("-g") + 1]);
        Assert.Contains("libx264", plain);
        Assert.Contains("18", plain);

        var video = PlaylistFfmpeg.VideoArgs("loop.mp4", "mix.mp3", "out.mp4", 12.5);
        Assert.Equal(new[] { "-stream_loop", "-1", "-i", "loop.mp4" }, video.Take(4));
        Assert.Equal("copy", video[video.ToList().IndexOf("-c:v") + 1]);
        Assert.Equal("320k", video[video.ToList().IndexOf("-b:a") + 1]);
        Assert.Equal("12.500000", video[video.ToList().IndexOf("-t") + 1]);
        Assert.Contains("-shortest", video);
        Assert.Contains("+faststart", video);
    }

    private static string Filter(IReadOnlyList<string> args) => args[args.ToList().IndexOf("-filter_complex") + 1];

    [Fact]
    public void TitleProposalsAreFilteredLikeInTheOldProduct()
    {
        var kept = Prompts.FilterTitles(
            ["Chrome Dawn", "1. Original Song", "“Night Pulse”", "chrome  dawn", "The Neon Highway Run", "Neon", "An extremely long title that goes on"],
            ["Original Song", "Neon Highway", "neon"],
            maxLength: 20);

        // 'Original Song' is forbidden as it is; 'The Neon Highway Run' contains a forbidden title of two words; 'Neon' is forbidden; the long one is too long.
        Assert.Equal(new[] { "Chrome Dawn", "Night Pulse" }, kept);
        Assert.Equal(2, Prompts.FilterTitles(["A", "B", "C"], [], 10, max: 2).Count);

        Assert.Equal(new[] { "X", "Y" }, Prompts.ReadTitles(Json("""{"titres": ["X", {"titre": "Y"}, 4]}""")));
        Assert.Equal(new[] { "Z" }, Prompts.ReadTitles(Json("""{"titles": ["Z"]}""")));
        Assert.Empty(Prompts.ReadTitles(Json("""{"other": 1}""")));
    }

    [Fact]
    public void ScenesAndHooksAreReadWithTheirOldAndNewKeys()
    {
        Assert.Equal(("A neon road.", "Clouds drift."), Prompts.ReadScene(Json("""{"image": " A neon  road. ", "mouvement": "Clouds drift."}""")).GetValueOrDefault());
        Assert.Equal(("A road.", ""), Prompts.ReadScene(Json("""{"scene": "A road."}""")).GetValueOrDefault());
        Assert.Null(Prompts.ReadScene(Json("""{"motion": "only motion"}""")));

        Assert.Equal(("One.\n\nTwo.", "night drives, focus"), Prompts.ReadHook(Json("""{"accroche": ["One.", "Two."], "pour": "Perfect for: night drives, focus."}""")).GetValueOrDefault());
        Assert.Equal(("One.\n\nTwo.", "x"), Prompts.ReadHook(Json("""{"hook": "One.\n\nTwo.", "perfectFor": ["x"]}""")).GetValueOrDefault());
        Assert.Null(Prompts.ReadHook(Json("""{"perfectFor": "x"}""")));

        Assert.Equal("Title\n\nHook\n\n\U0001F4FB Playlist:\n00:00 A\n\nPerfect for: drives", Prompts.AssembleDescription("Title", "Hook", "00:00 A", "drives"));
        Assert.Equal("Title", Prompts.AssembleDescription("Title ", null, " ", ""));
        Assert.Equal("2 h 05 (about 125 minutes)", Prompts.SpokenDuration(125 * 60));
        Assert.Equal("30 minutes", Prompts.SpokenDuration(30 * 60));
    }

    [Fact]
    public void TheJsonObjectOfAnAnswerIsFoundInsideFencesThoughtsAndText()
    {
        Assert.True(LlmJson.TryParseObject("""{"a": 1}""", out var plain));
        Assert.Equal(1, plain.GetProperty("a").GetInt32());
        Assert.True(LlmJson.TryParseObject("```json\n{\"a\": 2}\n```", out var fenced));
        Assert.Equal(2, fenced.GetProperty("a").GetInt32());
        Assert.True(LlmJson.TryParseObject("<think>maybe {\"a\": 0}</think>Sure! {\"a\": 3} Hope it helps.", out var wrapped));
        Assert.Equal(3, wrapped.GetProperty("a").GetInt32());
        Assert.False(LlmJson.TryParseObject("[1, 2]", out _));
        Assert.False(LlmJson.TryParseObject("echo: no json here", out _));
        Assert.False(LlmJson.TryParseObject("{\"a\": ", out _));
    }

    [Fact]
    public void TheThumbnailTextsAreChecked()
    {
        var ok = ThumbnailRenderer.Validate("  Neon \n Highway ", "  a   b ", "#abc", "TOP");
        Assert.Equal(new ThumbnailSpec("Neon Highway", "a b", "#abc", "top"), ok);
        Assert.Null(ThumbnailRenderer.Validate("T", " ", null, null).Subtitle);
        Assert.Equal("bottom", ThumbnailRenderer.Validate("T", null, null, null).Position);

        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.Validate(" ", null, null, null)).Status);
        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.Validate(new string('x', 81), null, null, null)).Status);
        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.Validate("T", new string('x', 101), null, null)).Status);
        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.Validate("T", null, "red", null)).Status);
        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.Validate("T", null, null, "middle")).Status);
    }

    [Fact]
    public void TheTitleIsAsBigAsItCanBeOnOneOrTwoLines()
    {
        var (one, oneSize) = ThumbnailRenderer.TitleLayout("HI", 1100);
        Assert.Equal(new[] { "HI" }, one);
        Assert.Equal(150, oneSize);

        var (lines, size) = ThumbnailRenderer.TitleLayout(string.Join(' ', Enumerable.Repeat("SYNTHWAVE", 5)), 1100);
        Assert.Equal(2, lines.Count);
        Assert.InRange(size, 12, 150);
        Assert.Equal("SYNTHWAVE SYNTHWAVE SYNTHWAVE SYNTHWAVE SYNTHWAVE", string.Join(' ', lines));

        Assert.Equal(400, Assert.Throws<MusicException>(() => ThumbnailRenderer.TitleLayout(new string('W', 300), 1100)).Status);
    }

    [Fact]
    public void TheThumbnailIsA1280x720JpegWithTheTitleOnTheChosenSide()
    {
        var dir = Directory.CreateTempSubdirectory("sia-thumb-").FullName;
        try
        {
            var black = Path.Combine(dir, "black.png");
            using (var surface = SKSurface.Create(new SKImageInfo(640, 360)))
            {
                surface.Canvas.Clear(SKColors.Black);
                using var data = surface.Snapshot().Encode(SKEncodedImageFormat.Png, 100);
                File.WriteAllBytes(black, data.ToArray());
            }

            var bottom = ThumbnailRenderer.Render(black, new ThumbnailSpec("SHINE ON", "A synthwave mix", "#ff3ec8", "bottom"));
            var top = ThumbnailRenderer.Render(black, new ThumbnailSpec("SHINE ON", null, "#ff3ec8", "top"));

            Assert.Equal(new byte[] { 0xFF, 0xD8 }, bottom.Take(2));
            Assert.InRange(bottom.Length, 5_000, 2_000_000);
            Assert.Equal((1280, 720), Size(bottom));
            // Text is white on a black picture: white pixels appear on the side of the position only.
            Assert.True(WhitePixels(bottom, 360, 720) > 500);
            Assert.Equal(0, WhitePixels(bottom, 0, 180));
            Assert.True(WhitePixels(top, 0, 360) > 500);
            Assert.Equal(0, WhitePixels(top, 540, 720));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static (int Width, int Height) Size(byte[] jpeg)
    {
        using var bitmap = SKBitmap.Decode(jpeg);
        return (bitmap.Width, bitmap.Height);
    }

    private static int WhitePixels(byte[] jpeg, int fromRow, int toRow)
    {
        using var bitmap = SKBitmap.Decode(jpeg);
        var count = 0;
        for (var y = fromRow; y < toRow; y++)
        {
            for (var x = 0; x < bitmap.Width; x++)
            {
                var p = bitmap.GetPixel(x, y);
                if (p.Red > 235 && p.Green > 235 && p.Blue > 235)
                {
                    count++;
                }
            }
        }

        return count;
    }
}
