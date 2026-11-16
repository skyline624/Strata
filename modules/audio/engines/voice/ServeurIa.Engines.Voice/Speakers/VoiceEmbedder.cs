using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using SherpaOnnx;

namespace ServeurIa.Engines.Voice.Speakers;

/// <summary>Speaker embeddings (3D-Speaker ERes2Net via sherpa-onnx). Compare two vectors with <see cref="Cosine"/>.</summary>
public sealed class VoiceEmbedder(IOptions<VoiceOptions> options, ILogger<VoiceEmbedder> logger) : IDisposable
{
    public const int SampleRate = 16000;

    /// <summary>Identifies the vector space: embeddings from different model ids must never be compared.</summary>
    public const string ModelId = "3dspeaker-eres2net-base-sv-zh-cn-16k";

    /// <summary>Below 0.5 s the extractor has too little speech for a meaningful vector.</summary>
    public const int MinSamples = SampleRate / 2;

    private readonly Lock _gate = new();
    private readonly Lazy<SpeakerEmbeddingExtractor> _extractor = new(
        () =>
        {
            var path = options.Value.Path(options.Value.SpeakerEmbeddingModel);
            var extractor = new SpeakerEmbeddingExtractor(new SpeakerEmbeddingExtractorConfig
            {
                Model = path,
                NumThreads = options.Value.NumThreads,
                Debug = 0,
                Provider = OnnxRuntimeSelector.SpeakerProvider,
            });
            logger.LogInformation("Speaker embedding model loaded from {Path} ({Provider})", path, OnnxRuntimeSelector.SpeakerProvider);
            return extractor;
        },
        LazyThreadSafetyMode.ExecutionAndPublication);

    public string RequiredFile => options.Value.Path(options.Value.SpeakerEmbeddingModel);

    public void Load() => _ = _extractor.Value;

    /// <param name="samples">Mono float samples at 16 kHz.</param>
    public float[] Embed(float[] samples)
    {
        if (samples.Length < MinSamples)
        {
            throw new ArgumentException($"audio too short for a voice embedding ({samples.Length / (double)SampleRate:F2}s, need 0.5s)");
        }

        var extractor = _extractor.Value;
        lock (_gate)
        {
            var stream = extractor.CreateStream();
            try
            {
                stream.AcceptWaveform(SampleRate, samples);
                stream.InputFinished();
                return extractor.IsReady(stream) ? extractor.Compute(stream) : throw new ArgumentException("audio too short for a voice embedding");
            }
            finally
            {
                stream.Dispose();
            }
        }
    }

    public static float Cosine(IReadOnlyList<float> a, IReadOnlyList<float> b)
    {
        if (a.Count != b.Count)
        {
            throw new ArgumentException("vectors must have the same length");
        }

        double dot = 0, na = 0, nb = 0;
        for (var i = 0; i < a.Count; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }

        return na == 0 || nb == 0 ? 0 : (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb)));
    }

    public void Dispose()
    {
        if (_extractor.IsValueCreated)
        {
            _extractor.Value.Dispose();
        }
    }
}
