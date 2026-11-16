using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace ServeurIa.Engines.Voice.Asr;

public sealed record TranscribedSegment(string Text, double Start, double End);

public sealed record Transcription(string Text, double DurationSeconds, IReadOnlyList<TranscribedSegment> Segments, IReadOnlyList<WordTiming> Words);

/// <summary>Speech to text with Parakeet TDT 0.6b v3 (int8). 25 European languages, language detected by the model.</summary>
public sealed class Transcriber(IOptions<VoiceOptions> options, OnnxRuntimeSelector onnx, ILogger<Transcriber> logger) : IDisposable
{
    public const int SampleRate = 16000;
    public const string ModelId = "parakeet-tdt-0.6b-v3-int8";

    /// <summary>Samples shorter than this (100 ms) carry nothing to recognise.</summary>
    private const int MinSamples = SampleRate / 10;

    private readonly Lazy<(ParakeetSessions Sessions, Vocabulary Vocabulary)> _model = new(
        () =>
        {
            var dir = options.Value.Path(options.Value.ParakeetDir);
            var sessions = new ParakeetSessions(dir, onnx.CreateSessionOptions());
            logger.LogInformation("Parakeet loaded from {Dir} ({Provider})", dir, onnx.Name);
            return (sessions, Vocabulary.Load(Path.Combine(dir, "vocab.txt")));
        },
        LazyThreadSafetyMode.ExecutionAndPublication);

    private static readonly string[] Files = ["nemo128.onnx", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt"];

    public IEnumerable<string> RequiredFiles => Files
        .Select(f => Path.Combine(options.Value.Path(options.Value.ParakeetDir), f));

    public void Load() => _ = _model.Value;

    /// <param name="samples">Mono float samples at 16 kHz.</param>
    /// <param name="progress">Called with (chunks done, chunks total).</param>
    public Transcription Transcribe(float[] samples, Action<int, int>? progress, CancellationToken ct)
    {
        var (sessions, vocabulary) = _model.Value;
        var chunks = AudioChunker.Split(samples, SampleRate);
        var words = new List<WordTiming>();
        var segments = new List<TranscribedSegment>();

        for (var i = 0; i < chunks.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            progress?.Invoke(i, chunks.Count);
            var (start, end) = chunks[i];
            if (end - start < MinSamples)
            {
                continue;
            }

            var chunk = samples[start..end];
            var (mel, melFrames) = sessions.Mel(chunk);
            var (encoded, frames) = sessions.Encode(mel, melFrames);
            var emissions = TdtDecoder.Decode(sessions, vocabulary, encoded, frames, ct);
            var chunkWords = TdtDecoder.BuildWords(emissions, vocabulary, (double)start / SampleRate, (double)end / SampleRate);
            if (chunkWords.Count == 0)
            {
                continue;
            }

            words.AddRange(chunkWords);
            segments.Add(new TranscribedSegment(string.Join(' ', chunkWords.Select(w => w.Text)), chunkWords[0].Start, chunkWords[^1].End));
        }

        progress?.Invoke(chunks.Count, chunks.Count);
        return new Transcription(string.Join(' ', segments.Select(s => s.Text)), (double)samples.Length / SampleRate, segments, words);
    }

    public void Dispose()
    {
        if (_model.IsValueCreated)
        {
            _model.Value.Sessions.Dispose();
        }
    }
}
