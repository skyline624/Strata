using System.Threading.Channels;
using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Audio;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;
using AudioGrpc = ServeurIa.Contracts.Audio.V1.Audio;

namespace ServeurIa.Engines.Voice;

/// <summary>The <c>Audio</c> gRPC service: thin glue between the protocol and the model services.</summary>
public sealed class VoiceAudioService(
    AudioLoader loader,
    Transcriber transcriber,
    Diarizer diarizer,
    VoiceEmbedder embedder,
    Synthesizer synthesizer,
    EngineActivity activity) : AudioGrpc.AudioBase
{
    public override async Task Transcribe(TranscribeRequest request, IServerStreamWriter<TranscribeEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        await Guard(async () =>
        {
            using var _ = activity.Begin();
            await responseStream.WriteAsync(new TranscribeEvent { Progress = new Progress { Done = 0, Total = 1, Stage = "decode" } }, ct);
            var samples = await loader.LoadAsync(request.Audio, Transcriber.SampleRate, ct);
            var result = await RunWithProgress(
                responseStream,
                "transcribe",
                progress => transcriber.Transcribe(samples, progress, ct),
                p => new TranscribeEvent { Progress = p },
                ct);
            await responseStream.WriteAsync(new TranscribeEvent { Result = result.ToProto(request.Language, request.WordTimestamps) }, ct);
        });
    }

    public override async Task Diarize(DiarizeRequest request, IServerStreamWriter<DiarizeEvent> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        await Guard(async () =>
        {
            using var _ = activity.Begin();
            await responseStream.WriteAsync(new DiarizeEvent { Progress = new Progress { Done = 0, Total = 1, Stage = "decode" } }, ct);
            var samples = await loader.LoadAsync(request.Audio, VoiceEmbedder.SampleRate, ct);
            int? speakers = request.HasNumSpeakers && request.NumSpeakers > 0 ? (int)request.NumSpeakers : null;
            float? threshold = request.HasClusteringThreshold ? request.ClusteringThreshold : null;
            var result = await RunWithProgress(
                responseStream,
                "diarize",
                progress => diarizer.Diarize(samples, speakers, threshold, progress, ct),
                p => new DiarizeEvent { Progress = p },
                ct);
            await responseStream.WriteAsync(new DiarizeEvent { Result = result.ToProto() }, ct);
        });
    }

    public override async Task<EmbedVoiceReply> EmbedVoice(EmbedVoiceRequest request, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        EmbedVoiceReply? reply = null;
        await Guard(async () =>
        {
            using var _ = activity.Begin();
            var samples = await loader.LoadAsync(request.Audio, VoiceEmbedder.SampleRate, ct);
            var vector = await Task.Run(() => embedder.Embed(samples), ct);
            reply = new EmbedVoiceReply { ModelId = VoiceEmbedder.ModelId, SpeechSeconds = (double)samples.Length / VoiceEmbedder.SampleRate };
            reply.Vector.AddRange(vector);
        });
        return reply!;
    }

    public override async Task Synthesize(SynthesizeRequest request, IServerStreamWriter<AudioChunk> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        await Guard(async () =>
        {
            using var _ = activity.Begin();
            float[]? reference = request.ReferenceAudio is null ? null : await loader.LoadAsync(request.ReferenceAudio, Synthesizer.NativeRate, ct);
            var synthesis = new SynthesisRequest(request.Text, request.Voice, request.Language, request.Speed, reference, request.ReferenceText, (int)request.SampleRate);

            // One piece is held back so the last chunk sent can carry final = true.
            using var pieces = synthesizer.Synthesize(synthesis, ct).GetEnumerator();
            SynthesizedAudio? held = null;
            while (await Task.Run(pieces.MoveNext, ct))
            {
                if (held is not null)
                {
                    await responseStream.WriteAsync(ProtoMapping.ToChunk(held.Samples, held.SampleRate, final: false), ct);
                }

                held = pieces.Current;
            }

            await responseStream.WriteAsync(
                held is null ? ProtoMapping.ToChunk([], Synthesizer.NativeRate, final: true) : ProtoMapping.ToChunk(held.Samples, held.SampleRate, final: true),
                ct);
        });
    }

    public override Task<ListVoicesReply> ListVoices(ListVoicesRequest request, ServerCallContext context)
    {
        var reply = new ListVoicesReply();
        reply.Voices.AddRange(synthesizer.ListVoices().Select(v => v.ToProto()));
        return Task.FromResult(reply);
    }

    /// <summary>Runs blocking inference on the thread pool and forwards its progress to the client, in order, as it happens.</summary>
    private static async Task<T> RunWithProgress<TEvent, T>(
        IServerStreamWriter<TEvent> stream,
        string stage,
        Func<Action<int, int>, T> work,
        Func<Progress, TEvent> wrap,
        CancellationToken ct)
    {
        var channel = Channel.CreateUnbounded<Progress>();
        var worker = Task.Run(
            () =>
            {
                try
                {
                    return work((done, total) => channel.Writer.TryWrite(new Progress { Done = done, Total = total, Stage = stage }));
                }
                finally
                {
                    channel.Writer.Complete();
                }
            },
            CancellationToken.None);

        try
        {
            await foreach (var progress in channel.Reader.ReadAllAsync(ct))
            {
                await stream.WriteAsync(wrap(progress), ct);
            }
        }
        catch (OperationCanceledException)
        {
            await worker.ContinueWith(_ => { }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default); // let the inference observe the cancellation
            throw;
        }

        return await worker;
    }

    /// <summary>Maps domain errors to gRPC status codes.</summary>
    private static async Task Guard(Func<Task> body)
    {
        try
        {
            await body();
        }
        catch (OperationCanceledException)
        {
            throw new RpcException(new Status(StatusCode.Cancelled, "cancelled"));
        }
        catch (Exception e) when (e is ArgumentException or InvalidDataException)
        {
            throw new RpcException(new Status(StatusCode.InvalidArgument, e.Message));
        }
        catch (FileNotFoundException e)
        {
            throw new RpcException(new Status(StatusCode.NotFound, e.Message));
        }
        catch (Exception e) when (e is NotSupportedException or DirectoryNotFoundException)
        {
            throw new RpcException(new Status(StatusCode.FailedPrecondition, e.Message));
        }
    }
}
