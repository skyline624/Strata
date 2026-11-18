using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Contracts.Engine.V1;

namespace ServeurIa.Engines.Voice.Tests;

/// <summary>The voice engine as the Brain sees it: a process on a Unix socket, every RPC of the Audio contract called once.</summary>
public class EngineContractTests
{
    private static readonly TimeSpan StartTimeout = TimeSpan.FromMinutes(5);

    [ModelsFact]
    [Trait("Category", "Models")]
    public async Task EveryRpcWorksAgainstTheRealEngine()
    {
        await using var engine = VoiceEngineProcess.Start(new Dictionary<string, string>
        {
            ["SERVEURIA_MODELS_DIR"] = Models.ModelsDir!,
            ["VOICE_ONNX_PROVIDER"] = Models.Provider,
        });

        var health = await engine.WaitForAsync(EngineState.Ready, StartTimeout);
        Assert.True(health.State == EngineState.Ready, $"{health.State}: {health.Message}\n{engine.Output}");

        var description = await engine.Engine.DescribeAsync(new DescribeRequest());
        Assert.Equal("audio", description.Module);
        Assert.Contains("transcribe", description.Capabilities);
        Assert.Equal(2, description.Models.Count);

        // ListVoices
        var voices = (await engine.Audio.ListVoicesAsync(new ListVoicesRequest())).Voices;
        Assert.Contains(voices, v => v.Id == "serena" && v.Model == "qwen3-tts-1.7b-customvoice" && !v.Cloning);

        var two = new AudioInput { Path = Models.Audio("3-two-speakers-en.wav") };

        // Transcribe: progress first, then the transcript with timed words.
        using (var call = engine.Audio.Transcribe(new TranscribeRequest { Audio = two, WordTimestamps = true, Language = "en" }))
        {
            var events = await ReadAll(call.ResponseStream);
            Assert.True(events.Count >= 3, "decode and transcribe progress, then the result");
            Assert.All(events[..^1], e => Assert.Equal(TranscribeEvent.EventOneofCase.Progress, e.EventCase));
            var transcript = events[^1].Result;
            Assert.False(string.IsNullOrWhiteSpace(transcript.Text));
            Assert.Equal("en", transcript.Language);
            Assert.NotEmpty(transcript.Words);
            Assert.All(transcript.Words.Zip(transcript.Words.Skip(1)), p => Assert.True(p.Second.Start >= p.First.Start));
            Assert.True(transcript.DurationSeconds > 10);
        }

        // Transcribe from raw PCM (the same recording, as float32 mono at 16 kHz) without word timestamps.
        var pcm = await Models.LoadAsync(two.Path, 16000, Models.Options());
        var pcmBytes = new byte[pcm.Length * 4];
        Buffer.BlockCopy(pcm, 0, pcmBytes, 0, pcmBytes.Length);
        using (var call = engine.Audio.Transcribe(new TranscribeRequest { Audio = new AudioInput { PcmF32Le = Google.Protobuf.ByteString.CopyFrom(pcmBytes), SampleRate = 16000, Channels = 1 } }))
        {
            var last = (await ReadAll(call.ResponseStream))[^1];
            Assert.False(string.IsNullOrWhiteSpace(last.Result.Text));
            Assert.Empty(last.Result.Words);
        }

        // Diarize: progress, then turns and one embedding per speaker with its model id.
        using (var call = engine.Audio.Diarize(new DiarizeRequest { Audio = two }))
        {
            var events = await ReadAll(call.ResponseStream);
            Assert.Equal(DiarizeEvent.EventOneofCase.Result, events[^1].EventCase);
            var result = events[^1].Result;
            Assert.Equal(2, result.Speakers.Count);
            Assert.All(result.Speakers, s => Assert.False(string.IsNullOrEmpty(s.ModelId)));
            Assert.NotEmpty(result.Turns);
        }

        // EmbedVoice
        var embedding = await engine.Audio.EmbedVoiceAsync(new EmbedVoiceRequest { Audio = two });
        Assert.NotEmpty(embedding.Vector);
        Assert.False(string.IsNullOrEmpty(embedding.ModelId));
        Assert.True(embedding.SpeechSeconds > 10);

        // Synthesize: PCM s16le chunks, the last one flagged final.
        using (var call = engine.Audio.Synthesize(new SynthesizeRequest { Text = "Hello there. This is the voice engine speaking.", Language = "en" }))
        {
            var chunks = new List<AudioChunk>();
            await foreach (var chunk in call.ResponseStream.ReadAllAsync())
            {
                chunks.Add(chunk);
            }

            Assert.True(chunks.Count >= 2, "one chunk per sentence");
            Assert.All(chunks, c => Assert.Equal(24000u, c.SampleRate));
            Assert.All(chunks[..^1], c => Assert.False(c.Final));
            Assert.True(chunks[^1].Final);
            Assert.True(chunks.Sum(c => c.PcmS16Le.Length) > 24000, "more than half a second of s16le audio");
        }

        // Errors map to gRPC status codes.
        var missing = await Assert.ThrowsAsync<RpcException>(async () =>
        {
            using var call = engine.Audio.Transcribe(new TranscribeRequest { Audio = new AudioInput { Path = "/no/such/file.wav" } });
            await ReadAll(call.ResponseStream);
        });
        Assert.Equal(StatusCode.NotFound, missing.StatusCode);
        var empty = await Assert.ThrowsAsync<RpcException>(async () => { using var call = engine.Audio.Synthesize(new SynthesizeRequest { Text = "  " }); await ReadAll(call.ResponseStream); });
        Assert.Equal(StatusCode.InvalidArgument, empty.StatusCode);

        // Cancelling a call stops it, and the engine keeps serving.
        using (var cts = new CancellationTokenSource())
        using (var call = engine.Audio.Diarize(new DiarizeRequest { Audio = two }, cancellationToken: cts.Token))
        {
            Assert.True(await call.ResponseStream.MoveNext(cts.Token)); // first progress event
            await cts.CancelAsync();
            var cancelled = await Assert.ThrowsAnyAsync<Exception>(async () =>
            {
                while (await call.ResponseStream.MoveNext(cts.Token))
                {
                }
            });
            Assert.True(cancelled is OperationCanceledException or RpcException { StatusCode: StatusCode.Cancelled }, cancelled.ToString());
        }

        Assert.Equal(EngineState.Ready, (await engine.WaitForAsync(EngineState.Ready, TimeSpan.FromSeconds(60))).State);

        // Shutdown: the engine replies, then exits.
        await engine.Engine.ShutdownAsync(new ShutdownRequest { GraceSeconds = 2 });
    }

    [Fact]
    public async Task ReportsFailedWhenModelsAreMissing()
    {
        var empty = Directory.CreateTempSubdirectory("voice-nomodels");
        try
        {
            await using var engine = VoiceEngineProcess.Start(new Dictionary<string, string>
            {
                ["SERVEURIA_MODELS_DIR"] = empty.FullName,
                ["VOICE_ONNX_PROVIDER"] = "cpu",
            });

            var health = await engine.WaitForAsync(EngineState.Ready, TimeSpan.FromSeconds(60));

            Assert.Equal(EngineState.Failed, health.State);
            Assert.Contains("missing model files", health.Message);
        }
        finally
        {
            empty.Delete(recursive: true);
        }
    }

    private static async Task<List<T>> ReadAll<T>(IAsyncStreamReader<T> stream)
    {
        var all = new List<T>();
        await foreach (var item in stream.ReadAllAsync())
        {
            all.Add(item);
        }

        return all;
    }
}
