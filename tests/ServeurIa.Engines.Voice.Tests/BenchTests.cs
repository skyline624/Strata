using System.Diagnostics;
using System.Globalization;
using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Contracts.Engine.V1;

namespace ServeurIa.Engines.Voice.Tests;

/// <summary>
/// Timings of the real engine process: start to READY, then every RPC twice (cold, warm), with the GPU memory seen by nvidia-smi.
/// Lines are written to the test output and appended to <c>VOICE_BENCH_OUT</c> when set (see scripts/gpu-smoke.sh).
/// Only timings and a sanity check: the functional assertions are in EngineContractTests.
/// </summary>
[Trait("Category", "Models")]
public sealed class BenchTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private static readonly string[] Recordings = ["0-four-speakers-zh.wav", "2-two-speakers-en.wav", "3-two-speakers-en.wav"];

    private const string ReferenceText = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs, said the old man slowly.";

    [ModelsFact]
    public async Task MeasuresEveryRpc()
    {
        var baseline = GpuUsedMib();
        var clock = Stopwatch.StartNew();
        await using var engine = VoiceEngineProcess.Start(new Dictionary<string, string>
        {
            ["SERVEURIA_MODELS_DIR"] = Models.ModelsDir!,
            ["VOICE_ONNX_PROVIDER"] = Models.Provider,
        });
        var health = await engine.WaitForAsync(EngineState.Ready, TimeSpan.FromMinutes(5));
        Assert.True(health.State == EngineState.Ready, $"{health.State}: {health.Message}\n{engine.Output}");
        Report("ready", $"provider={Models.Provider} seconds={clock.Elapsed.TotalSeconds:F1} vram_mib={GpuUsedMib() - baseline} message=\"{health.Message}\"");

        foreach (var file in Recordings)
        {
            var input = new AudioInput { Path = Models.Audio(file) };
            for (var run = 1; run <= 2; run++)
            {
                double duration = 0;
                var (seconds, vram) = await Measured(baseline, async () =>
                {
                    using var call = engine.Audio.Transcribe(new TranscribeRequest { Audio = input, WordTimestamps = true });
                    await foreach (var e in call.ResponseStream.ReadAllAsync())
                    {
                        if (e.EventCase == TranscribeEvent.EventOneofCase.Result)
                        {
                            duration = e.Result.DurationSeconds;
                        }
                    }
                });
                Report("transcribe", $"file={file} run={run} audio_s={duration:F1} seconds={seconds:F2} rtf={seconds / duration:F3} vram_mib={vram}");

                var speakers = 0;
                (seconds, vram) = await Measured(baseline, async () =>
                {
                    using var call = engine.Audio.Diarize(new DiarizeRequest { Audio = input });
                    await foreach (var e in call.ResponseStream.ReadAllAsync())
                    {
                        if (e.EventCase == DiarizeEvent.EventOneofCase.Result)
                        {
                            speakers = e.Result.Speakers.Count;
                        }
                    }
                });
                Report("diarize", $"file={file} run={run} audio_s={duration:F1} seconds={seconds:F2} rtf={seconds / duration:F3} speakers={speakers} vram_mib={vram}");
            }
        }

        const string text = "Hello there. This is the voice engine speaking. It says a few sentences so that the first chunk can be timed.";
        for (var run = 1; run <= 2; run++)
        {
            var (first, total, audio) = await Synthesize(engine, new SynthesizeRequest { Text = text, Language = "en" });
            Report("qwen3-customvoice", $"run={run} first_chunk_s={first:F2} total_s={total:F2} audio_s={audio:F1}");
        }

        if (!Models.HasQwenClone || Environment.GetEnvironmentVariable("VOICE_BENCH_CLONE") == "0")
        {
            Report("qwen3-base", "skipped=no-export-or-VOICE_BENCH_CLONE=0");
            return;
        }

        // Reference clip: Qwen3-TTS CustomVoice, as float32 at 24 kHz (what the engine resamples to).
        var reference = new List<byte>();
        using (var call = engine.Audio.Synthesize(new SynthesizeRequest { Text = ReferenceText, Voice = "serena", Language = "en" }))
        {
            await foreach (var chunk in call.ResponseStream.ReadAllAsync())
            {
                reference.AddRange(chunk.PcmS16Le);
            }
        }

        var s16 = reference.ToArray();
        var f32 = new byte[s16.Length / 2 * 4];
        for (var i = 0; i < s16.Length / 2; i++)
        {
            BitConverter.GetBytes(BitConverter.ToInt16(s16, i * 2) / 32768f).CopyTo(f32, i * 4);
        }

        for (var run = 1; run <= 2; run++)
        {
            var request = new SynthesizeRequest
            {
                Text = "Good morning everyone, this is a cloned voice speaking.",
                Language = "en",
                ReferenceText = ReferenceText,
                ReferenceAudio = new AudioInput { PcmF32Le = Google.Protobuf.ByteString.CopyFrom(f32), SampleRate = 24000, Channels = 1 },
            };
            var (first, total, audio) = (0.0, 0.0, 0.0);
            var (_, vram) = await Measured(baseline, async () => (first, total, audio) = await Synthesize(engine, request));
            Report("qwen3-base", $"run={run} first_chunk_s={first:F2} total_s={total:F2} audio_s={audio:F1} vram_mib={vram}");
        }

        Report("end", $"vram_mib={GpuUsedMib() - baseline}");
    }

    private static async Task<(double First, double Total, double AudioSeconds)> Synthesize(VoiceEngineProcess engine, SynthesizeRequest request)
    {
        var clock = Stopwatch.StartNew();
        double first = -1;
        long bytes = 0;
        using var call = engine.Audio.Synthesize(request);
        await foreach (var chunk in call.ResponseStream.ReadAllAsync())
        {
            first = first < 0 ? clock.Elapsed.TotalSeconds : first;
            bytes += chunk.PcmS16Le.Length;
        }

        Assert.True(bytes > 0, "no audio");
        return (first, clock.Elapsed.TotalSeconds, bytes / 2.0 / 24000);
    }

    /// <summary>Runs <paramref name="call"/> while polling nvidia-smi; returns its duration and the peak GPU memory it added.</summary>
    private static async Task<(double Seconds, long VramMib)> Measured(long baseline, Func<Task> call)
    {
        var clock = Stopwatch.StartNew();
        long peak = 0;
        using var stop = new CancellationTokenSource();
        var poller = Task.Run(async () =>
        {
            while (!stop.IsCancellationRequested)
            {
                peak = Math.Max(peak, GpuUsedMib() - baseline);
                await Task.Delay(100);
            }
        });
        await call();
        var seconds = clock.Elapsed.TotalSeconds;
        await stop.CancelAsync();
        await poller;
        return (seconds, peak);
    }

    /// <summary>Memory used on the visible GPU 0 in MiB, 0 when there is no nvidia-smi (CPU-only machine).</summary>
    private static long GpuUsedMib()
    {
        try
        {
            using var smi = Process.Start(new ProcessStartInfo("nvidia-smi", "--query-gpu=memory.used --format=csv,noheader,nounits -i 0")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
            })!;
            var line = smi.StandardOutput.ReadToEnd().Trim();
            smi.WaitForExit();
            return long.TryParse(line, NumberStyles.Integer, CultureInfo.InvariantCulture, out var mib) ? mib : 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return 0;
        }
    }

    private void Report(string what, string details)
    {
        var line = $"BENCH {what} {details}";
        output.WriteLine(line);
        if (Environment.GetEnvironmentVariable("VOICE_BENCH_OUT") is { Length: > 0 } path)
        {
            File.AppendAllText(path, line + "\n");
        }
    }
}
