using System.Diagnostics;
using Microsoft.Extensions.Options;
using ServeurIa.Contracts.Audio.V1;

namespace ServeurIa.Engines.Voice.Audio;

/// <summary>Turns a protocol <see cref="AudioInput"/> into mono float samples at the rate a model wants.</summary>
public sealed class AudioLoader(IOptions<VoiceOptions> options)
{
    public async Task<float[]> LoadAsync(AudioInput? input, int targetRate, CancellationToken ct)
    {
        switch (input?.SourceCase)
        {
            case AudioInput.SourceOneofCase.Path:
                return await DecodeFileAsync(input.Path, targetRate, ct);
            case AudioInput.SourceOneofCase.PcmF32Le:
                if (input.SampleRate == 0)
                {
                    throw new ArgumentException("sample_rate is required with pcm_f32le");
                }

                var interleaved = Pcm.FromF32le(input.PcmF32Le.Span);
                return Pcm.Resample(Pcm.Downmix(interleaved, input.Channels == 0 ? 1 : (int)input.Channels), (int)input.SampleRate, targetRate);
            default:
                throw new ArgumentException("audio is required (path or pcm_f32le)");
        }
    }

    private async Task<float[]> DecodeFileAsync(string path, int targetRate, CancellationToken ct)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"audio file not found: {path}", path);
        }

        var psi = new ProcessStartInfo(options.Value.FfmpegPath)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        foreach (var arg in new[] { "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", targetRate.ToString(System.Globalization.CultureInfo.InvariantCulture), "pipe:1" })
        {
            psi.ArgumentList.Add(arg);
        }

        using var process = Process.Start(psi) ?? throw new InvalidOperationException("could not start ffmpeg");
        await using var kill = ct.Register(() =>
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // already exited
            }
        });
        var stderr = process.StandardError.ReadToEndAsync(CancellationToken.None);
        using var buffer = new MemoryStream();
        await process.StandardOutput.BaseStream.CopyToAsync(buffer, CancellationToken.None);
        await process.WaitForExitAsync(CancellationToken.None);
        ct.ThrowIfCancellationRequested();
        if (process.ExitCode != 0)
        {
            throw new InvalidDataException($"ffmpeg failed to decode {path}: {(await stderr).Trim()}");
        }

        return Pcm.FromF32le(buffer.GetBuffer().AsSpan(0, (int)buffer.Length));
    }
}
