using System.Runtime.CompilerServices;
using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;
using AudioGrpc = ServeurIa.Contracts.Audio.V1.Audio;

namespace ServeurIa.Modules.Audio;

/// <summary>What the engine returns for a file: words always, speakers when diarization ran.</summary>
public sealed record EngineAnalysis(Transcript Transcript, Diarization? Diarization);

/// <summary>Every Audio engine call goes through here: lease from the scheduler, channel on the engine socket, dispose both.</summary>
public sealed class AudioEngineClient(IScheduler scheduler)
{
    private static readonly TimeSpan VoicesTtl = TimeSpan.FromMinutes(10);

    private readonly Lock _voicesGate = new();
    private readonly Dictionary<string, (DateTimeOffset At, IReadOnlyList<Voice> Voices)> _voices = [];

    // The engine is always named: with several audio engines, "any engine of the module" would be the first of the catalog.
    private Task<Lease> LeaseAsync(Guid accountId, WorkPriority priority, string engineId, string? modelId, CancellationToken ct) =>
        scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), SpeechModels.ModuleId, engineId, modelId, priority, accountId), ct);

    /// <summary>Transcribe, then Diarize when asked, in one lease. <paramref name="progress"/> gets (fraction 0..1, stage).</summary>
    public async Task<EngineAnalysis> AnalyzeAsync(
        Guid accountId,
        WorkPriority priority,
        string path,
        string? language,
        bool diarize,
        uint? numSpeakers,
        Func<double, string, Task>? progress,
        CancellationToken ct,
        uint? minSpeakers = null,
        uint? maxSpeakers = null, bool splitChannels = false)
    {
        await using var lease = await LeaseAsync(accountId, priority, SpeechModels.VoiceEngineId, null, ct);
        using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        var client = new AudioGrpc.AudioClient(channel);
        var weight = diarize ? 0.75 : 1.0;

        var request = new DiarizeRequest { Audio = new AudioInput { Path = path } };
        if (numSpeakers is { } n)
        {
            request.NumSpeakers = n;
        }
        if (minSpeakers is { } min)
        {
            request.MinSpeakers = min;
        }
        if (maxSpeakers is { } max)
        {
            request.MaxSpeakers = max;
        }

        var transcription = new TranscribeRequest { Audio = request.Audio, Language = language ?? "", WordTimestamps = true, SplitChannels = splitChannels };
        if (splitChannels && diarize)
        {
            transcription.ChannelDiarization = request;
        }

        Transcript? transcript = null;
        using (var call = client.Transcribe(
            transcription,
            cancellationToken: ct))
        {
            await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
            {
                if (ev.EventCase == TranscribeEvent.EventOneofCase.Progress && progress is not null)
                {
                    await progress(Fraction(ev.Progress) * weight, ev.Progress.Stage.Length > 0 ? ev.Progress.Stage : "transcribe");
                }
                else if (ev.EventCase == TranscribeEvent.EventOneofCase.Result)
                {
                    transcript = ev.Result;
                }
            }
        }

        if (transcript is null)
        {
            throw new InvalidOperationException("The audio engine returned no transcript.");
        }

        if (splitChannels)
        {
            if (!transcript.ChannelsAligned)
            {
                throw new InvalidOperationException("The installed audio engine does not support separate channels.");
            }
            var channels = new Diarization();
            channels.Speakers.Add(transcript.ChannelSpeakers);
            return new EngineAnalysis(transcript, channels);
        }

        if (!diarize)
        {
            return new EngineAnalysis(transcript, null);
        }

        Diarization? diarization = null;
        using (var call = client.Diarize(request, cancellationToken: ct))
        {
            await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
            {
                if (ev.EventCase == DiarizeEvent.EventOneofCase.Progress && progress is not null)
                {
                    await progress(weight + Fraction(ev.Progress) * (0.95 - weight), "diarize");
                }
                else if (ev.EventCase == DiarizeEvent.EventOneofCase.Result)
                {
                    diarization = ev.Result;
                }
            }
        }

        return new EngineAnalysis(transcript, diarization ?? new Diarization());
    }

    public async Task<EmbedVoiceReply> EmbedAsync(Guid accountId, string path, CancellationToken ct)
    {
        await using var lease = await LeaseAsync(accountId, WorkPriority.Interactive, SpeechModels.VoiceEngineId, null, ct);
        using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        return await new AudioGrpc.AudioClient(channel).EmbedVoiceAsync(
            new EmbedVoiceRequest { Audio = new AudioInput { Path = path } },
            cancellationToken: ct);
    }

    /// <summary>Streams chunks from the routed engine; the lease lives as long as the enumeration.</summary>
    public async IAsyncEnumerable<AudioChunk> SynthesizeAsync(
        Guid accountId,
        SpeechRoute route,
        SynthesizeRequest request,
        [EnumeratorCancellation] CancellationToken ct)
    {
        await using var lease = await LeaseAsync(accountId, WorkPriority.Interactive, route.Model.EngineId, route.ModelId, ct);
        using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        using var call = new AudioGrpc.AudioClient(channel).Synthesize(request, cancellationToken: ct);
        await foreach (var chunk in call.ResponseStream.ReadAllAsync(ct))
        {
            yield return chunk;
        }
    }

    /// <summary>Built-in voices of an engine; cached per engine because asking starts it.</summary>
    public async Task<IReadOnlyList<Voice>> ListVoicesAsync(Guid accountId, CancellationToken ct, string engineId = SpeechModels.VoiceEngineId)
    {
        lock (_voicesGate)
        {
            if (_voices.TryGetValue(engineId, out var cached) && DateTimeOffset.UtcNow - cached.At < VoicesTtl)
            {
                return cached.Voices;
            }
        }

        await using var lease = await LeaseAsync(accountId, WorkPriority.Interactive, engineId, null, ct);
        using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        var reply = await new AudioGrpc.AudioClient(channel).ListVoicesAsync(new ListVoicesRequest(), cancellationToken: ct);
        var voices = reply.Voices.ToList();
        lock (_voicesGate)
        {
            _voices[engineId] = (DateTimeOffset.UtcNow, voices);
        }

        return voices;
    }

    private static double Fraction(Progress p) => p.Total > 0 ? Math.Clamp(p.Done / p.Total, 0, 1) : 0;
}
