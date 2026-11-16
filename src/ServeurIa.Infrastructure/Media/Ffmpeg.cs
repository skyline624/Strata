using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.Options;

namespace ServeurIa.Infrastructure.Media;

/// <summary>Settings of the media library and of the modules that run ffmpeg (configuration section <c>Media</c>).</summary>
public sealed class MediaOptions
{
    /// <summary>ffmpeg executable (thumbnails, contact sheets, montages); looked up on the <c>PATH</c> by default.</summary>
    public string FfmpegPath { get; set; } = "ffmpeg";

    public string FfprobePath { get; set; } = "ffprobe";
}

/// <summary>What ffprobe tells about a file.</summary>
public sealed record MediaProbe(bool HasVideo, bool HasAudio, int? Width, int? Height, double? DurationSeconds, double? Fps);

/// <summary>ffmpeg and ffprobe as child processes. Cancelling the token kills the whole process tree.</summary>
public sealed class Ffmpeg(IOptions<MediaOptions> options)
{
    private readonly MediaOptions _options = options.Value;

    /// <summary>Runs ffmpeg; <paramref name="onProgress"/> gets the <c>key=value</c> lines of <c>-progress</c> when asked. Returns stderr.</summary>
    public async Task<string> RunAsync(IEnumerable<string> args, CancellationToken ct, Func<string, string, Task>? onProgress = null)
    {
        var (exit, _, error) = await ExecuteAsync(
            _options.FfmpegPath,
            onProgress is null ? ["-nostdin", "-hide_banner", "-y", "-v", "error", .. args] : ["-nostdin", "-hide_banner", "-y", "-v", "error", "-nostats", "-progress", "pipe:1", .. args],
            onProgress,
            ct);
        return exit == 0 ? error : throw new InvalidOperationException($"ffmpeg failed ({exit}): {Tail(error)}");
    }

    /// <summary>Null when ffprobe is not installed; throws <see cref="InvalidDataException"/> when the file is not media.</summary>
    public async Task<MediaProbe?> ProbeAsync(string path, CancellationToken ct)
    {
        (int Exit, string Out, string Error) result;
        try
        {
            result = await ExecuteAsync(_options.FfprobePath, ["-v", "error", "-print_format", "json", "-show_format", "-show_streams", path], null, ct);
        }
        catch (Win32Exception)
        {
            return null;
        }

        if (result.Exit != 0)
        {
            throw new InvalidDataException($"ffprobe could not read the file: {Tail(result.Error)}");
        }

        using var doc = JsonDocument.Parse(result.Out);
        var streams = doc.RootElement.TryGetProperty("streams", out var s) ? s.EnumerateArray().ToList() : [];
        var video = streams.FirstOrDefault(x => Str(x, "codec_type") == "video");
        var hasVideo = video.ValueKind == JsonValueKind.Object;
        var duration = Number(doc.RootElement.TryGetProperty("format", out var f) ? f : default, "duration")
            ?? streams.Select(x => Number(x, "duration")).FirstOrDefault(d => d is not null);
        return new MediaProbe(
            hasVideo,
            streams.Any(x => Str(x, "codec_type") == "audio"),
            hasVideo ? (int?)Number(video, "width") : null,
            hasVideo ? (int?)Number(video, "height") : null,
            duration,
            hasVideo ? Rate(Str(video, "r_frame_rate")) : null);
    }

    private static async Task<(int Exit, string Out, string Error)> ExecuteAsync(string exe, IEnumerable<string> args, Func<string, string, Task>? onProgress, CancellationToken ct)
    {
        var psi = new ProcessStartInfo(exe)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            RedirectStandardInput = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = Process.Start(psi) ?? throw new InvalidOperationException($"could not start {exe}");
        process.StandardInput.Close();
        await using var kill = ct.Register(() =>
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // Already gone.
            }
        });

        var error = process.StandardError.ReadToEndAsync(CancellationToken.None);
        var output = Task.Run(
            async () =>
            {
                var text = new System.Text.StringBuilder();
                while (await process.StandardOutput.ReadLineAsync(CancellationToken.None) is { } line)
                {
                    if (onProgress is null)
                    {
                        text.AppendLine(line);
                    }
                    else if (line.IndexOf('=', StringComparison.Ordinal) is > 0 and var eq)
                    {
                        await onProgress(line[..eq], line[(eq + 1)..]);
                    }
                }

                return text.ToString();
            },
            CancellationToken.None);
        await process.WaitForExitAsync(CancellationToken.None);
        var (stdout, stderr) = (await output, await error);
        ct.ThrowIfCancellationRequested();
        return (process.ExitCode, stdout, stderr);
    }

    private static string Tail(string error) => error.Length > 600 ? "…" + error[^600..] : error.Trim();

    private static string? Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static double? Number(JsonElement e, string name)
    {
        if (e.ValueKind != JsonValueKind.Object || !e.TryGetProperty(name, out var v))
        {
            return null;
        }

        return v.ValueKind switch
        {
            JsonValueKind.Number => v.GetDouble(),
            JsonValueKind.String when double.TryParse(v.GetString(), CultureInfo.InvariantCulture, out var d) => d,
            _ => null,
        };
    }

    /// <summary>"24000/1001" to 23.976.</summary>
    private static double? Rate(string? rate)
    {
        var parts = (rate ?? "").Split('/');
        return parts.Length == 2
            && double.TryParse(parts[0], CultureInfo.InvariantCulture, out var n)
            && double.TryParse(parts[1], CultureInfo.InvariantCulture, out var d)
            && d > 0 && n > 0
            ? n / d
            : null;
    }
}
