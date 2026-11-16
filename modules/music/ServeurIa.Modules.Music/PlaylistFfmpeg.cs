using System.Globalization;

namespace ServeurIa.Modules.Music;

/// <summary>
/// The ffmpeg arguments of the playlist jobs, ported from the old studio (<c>infrastructure/montage.py</c>). The
/// <see cref="ServeurIa.Infrastructure.Media.Ffmpeg"/> runner adds <c>-nostdin -hide_banner -y -v error</c>.
/// </summary>
public static class PlaylistFfmpeg
{
    public const int AudioRate = 48000;
    public const int Width = 1920;
    public const int Height = 1080;
    public const int Fps = 30;

    /// <summary>A still image is looped for this long: one key frame every ten seconds is enough for a picture that does not move.</summary>
    public const int StillLoopSeconds = 10;

    public const string Xfade = "xfade";
    public const string PingPong = "pingpong";
    public const string Plain = "plain";

    public static readonly IReadOnlyList<string> LoopModes = [Xfade, PingPong, Plain];

    /// <summary>
    /// First audio stream of a track as 48 kHz stereo FLAC, uncompressed: tracks of any rate and channel count have the same
    /// format before they are joined, and their length is exact to the sample.
    /// </summary>
    public static IReadOnlyList<string> NormalizeArgs(string source, string output) =>
        ["-i", source, "-map", "0:a:0", "-map_metadata", "-1", "-ar", Invariant(AudioRate), "-ac", "2", "-c:a", "flac", "-compression_level", "0", output];

    /// <summary>
    /// The normalised tracks end to end, with an equal-power (qsin) cross-fade of <paramref name="fade"/> seconds when it is above
    /// zero. mp3 at 320 kb/s or 16-bit wav.
    /// </summary>
    public static IReadOnlyList<string> AssembleArgs(IReadOnlyList<string> tracks, string output, double fade, string format, string? title)
    {
        var inputs = tracks.SelectMany(t => new[] { "-i", t }).ToList();
        string filter, label;
        if (tracks.Count == 1)
        {
            (filter, label) = ("[0:a]anull[a]", "a");
        }
        else if (fade > 0)
        {
            var steps = new List<string>();
            label = "0:a";
            for (var i = 1; i < tracks.Count; i++)
            {
                var next = i < tracks.Count - 1 ? $"x{i}" : "a";
                steps.Add($"[{label}][{i}:a]acrossfade=d={F(fade)}:c1=qsin:c2=qsin[{next}]");
                label = next;
            }

            filter = string.Join(';', steps);
        }
        else
        {
            filter = string.Concat(Enumerable.Range(0, tracks.Count).Select(i => $"[{i}:a]")) + $"concat=n={tracks.Count}:v=0:a=1[a]";
            label = "a";
        }

        string[] encoding = format == "mp3"
            ? ["-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3"]
            : ["-c:a", "pcm_s16le", "-rf64", "auto"];
        return
        [
            .. inputs,
            "-filter_complex", filter,
            "-map", $"[{label}]",
            "-map_metadata", "-1",
            .. (title is { Length: > 0 } ? new[] { "-metadata", $"title={title}" } : []),
            "-ar", Invariant(AudioRate), "-ac", "2",
            .. encoding,
            output,
        ];
    }

    /// <summary>
    /// (frames of the clip, frames of the cross-fade) at 30 fps. The fade only exists in xfade mode, never exceeds half of the clip,
    /// and is dropped when it is shorter than two frames.
    /// </summary>
    public static (int Frames, int FadeFrames) LoopFrames(double clipSeconds, string mode, double fadeSeconds)
    {
        var frames = Math.Max(1, (int)Math.Round(clipSeconds * Fps, MidpointRounding.ToEven));
        var fade = mode == Xfade ? (int)Math.Round(fadeSeconds * Fps, MidpointRounding.ToEven) : 0;
        fade = Math.Min(fade, frames / 2);
        return (frames, fade >= 2 ? fade : 0);
    }

    /// <summary>
    /// Encodes once, in H.264 1080p 30 fps without sound, the loop that the video repeats under the audio. A still image gives ten
    /// seconds of the same picture. A clip of <paramref name="frames"/> frames is kept as it is (plain), followed by itself reversed
    /// (pingpong), or shortened by <paramref name="fadeFrames"/> frames whose end melts into its start (xfade), so that the last frame
    /// of the loop leads to the first without a jump. No B-frames: the copy of the loop then stops at the frame with the audio.
    /// </summary>
    public static IReadOnlyList<string> LoopArgs(string background, string output, bool image, string mode, int frames, int fadeFrames)
    {
        string[] input = image ? ["-loop", "1", "-framerate", Invariant(Fps), "-t", Invariant(StillLoopSeconds)] : [];
        var framing = $"[0:v]scale={Width}:{Height}:force_original_aspect_ratio=increase:flags=lanczos,crop={Width}:{Height},setsar=1,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,fps={Fps}";
        string filter;
        if (image || mode == Plain || (mode == Xfade && fadeFrames < 2))
        {
            filter = $"{framing}[v]";
        }
        else if (mode == PingPong)
        {
            // The way back skips its first and last frames, already shown by the way out and by the next loop.
            filter = $"{framing},split[a][b];[b]reverse,trim=start_frame=1:end_frame={Math.Max(2, frames - 1)},setpts=PTS-STARTPTS[r];[a][r]concat=n=2:v=1:a=0[v]";
        }
        else
        {
            var rest = frames - fadeFrames;
            var fadeSeconds = (fadeFrames - 1) / (double)Fps;
            // The end of the clip (the fade) melts into its start; xfade ends one frame before the end of the tail in case the
            // conversion to 30 fps produced one frame less than planned.
            filter = $"{framing},split[a][b];"
                + $"[a]trim=start_frame={rest},setpts=PTS-STARTPTS[queue];"
                + $"[b]trim=start_frame=0:end_frame={rest},setpts=PTS-STARTPTS[corps];"
                + $"[queue][corps]xfade=transition=fade:duration={fadeSeconds.ToString("0.000000", CultureInfo.InvariantCulture)}:offset=0[v]";
        }

        return
        [
            .. input,
            "-i", background,
            "-filter_complex", filter,
            "-map", "[v]", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-bf", "0",
            .. (image ? new[] { "-tune", "stillimage" } : []),
            "-g", Invariant(Fps * (image ? StillLoopSeconds : 2)),
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            output,
        ];
    }

    /// <summary>
    /// The loop repeated under the audio without re-encoding the picture: only the audio is encoded (AAC 320 kb/s, 48 kHz).
    /// The loop is endless, so <c>-t</c> bounds the output to the audio length even when <c>-shortest</c> would not.
    /// </summary>
    public static IReadOnlyList<string> VideoArgs(string loop, string audio, string output, double durationSeconds) =>
    [
        "-stream_loop", "-1", "-i", loop,
        "-i", audio,
        "-map", "0:v:0", "-map", "1:a:0",
        "-map_metadata", "-1",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "320k", "-ar", Invariant(AudioRate), "-ac", "2",
        "-shortest",
        "-t", durationSeconds.ToString("0.000000", CultureInfo.InvariantCulture),
        "-movflags", "+faststart",
        output,
    ];

    public static string F(double seconds) => seconds.ToString("0.###", CultureInfo.InvariantCulture);

    private static string Invariant(int value) => value.ToString(CultureInfo.InvariantCulture);
}
