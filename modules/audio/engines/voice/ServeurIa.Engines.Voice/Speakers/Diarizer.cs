using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using SherpaOnnx;

namespace ServeurIa.Engines.Voice.Speakers;

public sealed record SpeakerSpan(string Speaker, double Start, double End);

public sealed record SpeakerVoice(string Speaker, float[] Vector, double SpeechSeconds);

public sealed record DiarizationResult(IReadOnlyList<SpeakerSpan> Turns, IReadOnlyList<SpeakerVoice> Speakers);

/// <summary>Who spoke when: pyannote-3.0 segmentation + 3D-Speaker embeddings, clustered by sherpa-onnx.</summary>
public sealed class Diarizer(IOptions<VoiceOptions> options, VoiceEmbedder embedder, ILogger<Diarizer> logger) : IDisposable
{
    /// <summary>Speech used to compute one speaker's embedding: the longest turns first, up to this many seconds.</summary>
    private const double MaxEmbeddingSeconds = 30;

    private readonly Lock _gate = new();
    private readonly Lazy<OfflineSpeakerDiarization> _diarization = new(
        () =>
        {
            var o = options.Value;
            var config = new OfflineSpeakerDiarizationConfig { MinDurationOn = o.MinDurationOn, MinDurationOff = o.MinDurationOff };
            config.Segmentation.Pyannote.Model = o.Path(o.SegmentationModel);
            config.Segmentation.NumThreads = o.NumThreads;
            config.Segmentation.Provider = OnnxRuntimeSelector.SpeakerProvider;
            config.Embedding.Model = o.Path(o.SpeakerEmbeddingModel);
            config.Embedding.NumThreads = o.NumThreads;
            config.Embedding.Provider = OnnxRuntimeSelector.SpeakerProvider;
            config.Clustering.NumClusters = -1;
            config.Clustering.Threshold = o.ClusteringThreshold;
            logger.LogInformation("Diarization loaded ({Provider})", OnnxRuntimeSelector.SpeakerProvider);
            return new OfflineSpeakerDiarization(config);
        },
        LazyThreadSafetyMode.ExecutionAndPublication);

    public IEnumerable<string> RequiredFiles => [options.Value.Path(options.Value.SegmentationModel), embedder.RequiredFile];

    public void Load()
    {
        embedder.Load();
        _ = _diarization.Value;
    }

    /// <param name="samples">Mono float samples at 16 kHz.</param>
    /// <param name="numSpeakers">Fixed speaker count, or null to cluster by threshold.</param>
    /// <param name="threshold">Clustering threshold override (higher = fewer speakers), or null for the default.</param>
    /// <param name="progress">Called with (chunks processed, chunks total).</param>
    public DiarizationResult Diarize(float[] samples, int? numSpeakers, float? threshold, Action<int, int>? progress, CancellationToken ct)
    {
        var diarization = _diarization.Value;
        OfflineSpeakerDiarizationSegment[] segments;
        lock (_gate)
        {
            var clustering = new OfflineSpeakerDiarizationConfig();
            clustering.Clustering.NumClusters = numSpeakers ?? -1;
            clustering.Clustering.Threshold = threshold ?? options.Value.ClusteringThreshold;
            diarization.SetConfig(clustering);

            // A non-zero return from the native callback stops the run.
            segments = diarization.ProcessWithCallback(
                samples,
                (done, total, _) =>
                {
                    progress?.Invoke(done, total);
                    return ct.IsCancellationRequested ? 1 : 0;
                },
                IntPtr.Zero);
        }

        ct.ThrowIfCancellationRequested();
        return Build(segments.Select(s => (s.Speaker, (double)s.Start, (double)s.End)).ToList(), samples);
    }

    public void Dispose()
    {
        if (_diarization.IsValueCreated)
        {
            _diarization.Value.Dispose();
        }
    }

    /// <summary>Renames clusters SPEAKER_00, SPEAKER_01… by first appearance and embeds each speaker.</summary>
    private DiarizationResult Build(List<(int Cluster, double Start, double End)> segments, float[] samples)
    {
        segments.Sort((a, b) => a.Start.CompareTo(b.Start));
        var names = new Dictionary<int, string>();
        foreach (var s in segments)
        {
            names.TryAdd(s.Cluster, $"SPEAKER_{names.Count:D2}");
        }

        var turns = segments.Select(s => new SpeakerSpan(names[s.Cluster], s.Start, s.End)).ToList();
        var voices = new List<SpeakerVoice>();
        foreach (var (cluster, name) in names)
        {
            var own = segments.Where(s => s.Cluster == cluster).ToList();
            var audio = new List<float>();
            foreach (var s in own.OrderByDescending(s => s.End - s.Start))
            {
                if (audio.Count >= MaxEmbeddingSeconds * VoiceEmbedder.SampleRate)
                {
                    break;
                }

                var from = Math.Clamp((int)(s.Start * VoiceEmbedder.SampleRate), 0, samples.Length);
                var to = Math.Clamp((int)(s.End * VoiceEmbedder.SampleRate), from, samples.Length);
                audio.AddRange(samples.AsSpan(from, to - from));
            }

            var speech = own.Sum(s => s.End - s.Start);
            if (audio.Count >= VoiceEmbedder.MinSamples)
            {
                voices.Add(new SpeakerVoice(name, embedder.Embed([.. audio]), speech));
            }
            else
            {
                logger.LogWarning("{Speaker} has only {Seconds:F2}s of speech: no embedding", name, speech);
            }
        }

        return new DiarizationResult(turns, voices);
    }
}
