using System.Buffers.Binary;
using Grpc.Core;
using ServeurIa.Contracts.Music.V1;
using MusicGrpc = ServeurIa.Contracts.Music.V1.Music;

namespace ServeurIa.FakeEngine;

/// <summary>
/// Deterministic song engine. <c>GenerateSong</c> walks the four stages the real one reports: <c>abc</c> (only when it has to write
/// the score, that is chain of thought other than off and no score given), <c>tokens</c>, <c>synthesis</c> (<c>steps</c> ticks) and
/// <c>decode</c>, <c>FAKE_ENGINE_VIDEO_STEP_MS</c> ms per tick; then it writes a small valid WAV (48 kHz stereo 16 bit, a quarter of
/// a second, a tone whose pitch follows the seed so that two seeds give two files) at <c>output_path</c>. The ABC score it returns
/// is the given one, or a short one that echoes the request (style, steps, cfg, chain of thought, seed). Lyrics starting with FAIL
/// make the call fail; lyrics starting with HOLD stop at the first <c>tokens</c> tick until the call is cancelled.
/// </summary>
internal sealed class FakeMusicService : MusicGrpc.MusicBase
{
    public const string ModelId = "fake-music";

    private const int SampleRate = 48_000;
    private const double Seconds = 0.25;

    public override async Task GenerateSong(SongRequest request, IServerStreamWriter<SongEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        if (request.Lyrics.StartsWith("FAIL", StringComparison.Ordinal))
        {
            throw new RpcException(new Status(StatusCode.Internal, "fake music engine: out of memory"));
        }

        var seed = request.HasSeed ? request.Seed : 42UL;
        var steps = request.Steps == 0 ? 4 : (int)request.Steps;
        var delay = FakeEnv.Int("FAKE_ENGINE_VIDEO_STEP_MS", 20);
        var abc = request.AbcScore;
        if (abc.Length == 0 && request.ChainOfThought != ChainOfThought.Off)
        {
            abc = Score(request.Style, steps, request.HasCfg ? request.Cfg : null, request.ChainOfThought, seed);
            await Stage(responseStream, "abc", 2, delay, ct);
        }

        for (var i = 1; i <= 3; i++)
        {
            await Task.Delay(delay, ct);
            await responseStream.WriteAsync(new SongEvent { Progress = new Progress { Done = i, Total = 3, Stage = "tokens" } }, ct);
            if (i == 1 && request.Lyrics.StartsWith("HOLD", StringComparison.Ordinal))
            {
                await Task.Delay(Timeout.Infinite, ct);
            }
        }

        // Synthesis lasts longer than one poll of the tests even on a slow CI runner (20 ms a step was missed there).
        await Stage(responseStream, "synthesis", steps, delay * 5, ct);
        await Stage(responseStream, "decode", 3, delay, ct);
        await File.WriteAllBytesAsync(request.OutputPath, Wav(seed), ct);
        await responseStream.WriteAsync(
            new SongEvent { Result = new SongResult { OutputPath = request.OutputPath, DurationSeconds = Seconds, Seed = seed, AbcScore = abc, MetricsJson = Metrics(steps, request.Lyrics) } },
            ct);
    }

    public override async Task GenerateScore(ScoreRequest request, IServerStreamWriter<ScoreEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        if (request.Lyrics.StartsWith("FAIL", StringComparison.Ordinal))
        {
            throw new RpcException(new Status(StatusCode.Internal, "fake music engine: out of memory"));
        }

        var seed = request.HasSeed ? request.Seed : 42UL;
        var delay = FakeEnv.Int("FAKE_ENGINE_VIDEO_STEP_MS", 20);
        for (var i = 1; i <= 2; i++)
        {
            await Task.Delay(delay, ct);
            await responseStream.WriteAsync(new ScoreEvent { Progress = new Progress { Done = i, Total = 2, Stage = "abc" } }, ct);
        }

        await responseStream.WriteAsync(
            new ScoreEvent { Result = new ScoreResult { AbcScore = Score(request.Style, 0, null, request.ChainOfThought, seed), Seed = seed, MetricsJson = "{}" } },
            ct);
    }

    public override Task<ListMusicModelsReply> ListModels(ListMusicModelsRequest request, ServerCallContext context)
    {
        var reply = new ListMusicModelsReply();
        reply.Models.Add(new MusicModelInfo { Id = ModelId, Languages = { "en", "zh" }, MaxSeconds = 240 });
        return Task.FromResult(reply);
    }

    // The real engine reports what it noticed in the lyrics under "warnings".
    private static string Metrics(int steps, string lyrics) =>
        "{\"steps\":" + steps + ",\"warnings\":[" + (lyrics.Contains('[', StringComparison.Ordinal) ? "" : "\"No section tag in the lyrics.\"") + "]}";

    private static async Task Stage(IServerStreamWriter<SongEvent> stream, string stage, int ticks, int delay, CancellationToken ct)
    {
        for (var i = 1; i <= ticks; i++)
        {
            await Task.Delay(delay, ct);
            await stream.WriteAsync(new SongEvent { Progress = new Progress { Done = i, Total = ticks, Stage = stage } }, ct);
        }
    }

    private static string Score(string style, int steps, float? cfg, ChainOfThought cot, ulong seed) =>
        $"X:1\nT:Fake song\nM:4/4\nL:1/8\nK:C\n%style={style}\n%steps={steps} cfg={cfg?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "none"} cot={cot} seed={seed}\nCDEF GABc|";

    private static byte[] Wav(ulong seed)
    {
        var frames = (int)(SampleRate * Seconds);
        var data = new byte[frames * 4];
        var hertz = 200 + (double)(seed % 300);
        for (var i = 0; i < frames; i++)
        {
            var sample = (short)(Math.Sin(2 * Math.PI * hertz * i / SampleRate) * 8000);
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(i * 4), sample);
            BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan((i * 4) + 2), sample);
        }

        var wav = new byte[44 + data.Length];
        "RIFF"u8.CopyTo(wav);
        BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(4), 36 + data.Length);
        "WAVEfmt "u8.CopyTo(wav.AsSpan(8));
        BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(16), 16);
        BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(20), 1);
        BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(22), 2);
        BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(24), SampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(28), SampleRate * 4);
        BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(32), 4);
        BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(34), 16);
        "data"u8.CopyTo(wav.AsSpan(36));
        BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(40), data.Length);
        data.CopyTo(wav.AsSpan(44));
        return wav;
    }
}
