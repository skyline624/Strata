using System.Text;
using Microsoft.Extensions.Options;
using SherpaOnnx;

namespace ServeurIa.Engines.Voice.Asr;

/// <summary>Whisper honors an explicit French language hint and produces alignment timestamps.</summary>
public sealed class FrenchTranscriber(IOptions<VoiceOptions> options, OnnxRuntimeSelector onnx) : IDisposable
{
    public const string ModelId = "whisper-large-v3-turbo-attention-int8";

    private readonly Lock _gate = new();
    private readonly Lazy<OfflineRecognizer> _recognizer = new(() => Create(options.Value, onnx.Name));

    public static bool IsFrench(string language) =>
        language.Equals("fr", StringComparison.OrdinalIgnoreCase)
        || language.StartsWith("fr-", StringComparison.OrdinalIgnoreCase)
        || language.Equals("french", StringComparison.OrdinalIgnoreCase);

    public Transcription Transcribe(float[] samples, Action<int, int> progress, CancellationToken ct)
    {
        const int rate = Transcriber.SampleRate;
        // Sherpa's Whisper decoder reserves the last half-second of each 30-second window for padding.
        var chunks = AudioChunker.Split(samples, rate, maxSeconds: 29);
        var words = new List<WordTiming>();
        var segments = new List<TranscribedSegment>();
        for (var i = 0; i < chunks.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            progress(i, chunks.Count);
            var (start, end) = chunks[i];
            if (end - start < rate / 10)
            {
                continue;
            }

            OfflineRecognizerResult result;
            lock (_gate)
            {
                ct.ThrowIfCancellationRequested();
                var recognizer = _recognizer.Value;
                using var stream = recognizer.CreateStream();
                stream.AcceptWaveform(rate, samples[start..end]);
                recognizer.Decode(stream);
                result = stream.Result;
            }

            var text = result.Text.Trim();
            if (text.Length == 0)
            {
                continue;
            }

            var timed = BuildWords(result.Tokens, result.Timestamps, result.Durations, (double)start / rate, (double)(end - start) / rate);
            if (timed.Count == 0)
            {
                throw new InvalidDataException("French transcription returned text without word timestamps.");
            }

            words.AddRange(timed);
            segments.Add(new TranscribedSegment(text, timed[0].Start, timed[^1].End));
        }

        ct.ThrowIfCancellationRequested();
        progress(chunks.Count, chunks.Count);
        return new Transcription(string.Join(' ', segments.Select(s => s.Text)), (double)samples.Length / rate, segments, words);
    }

    internal static List<WordTiming> BuildWords(string[] tokens, float[]? starts, float[]? durations, double offset, double length)
    {
        var words = new List<WordTiming>();
        if (starts is null || durations is null || starts.Length != tokens.Length || durations.Length != tokens.Length)
        {
            return words;
        }

        var word = new StringBuilder();
        double start = 0, end = 0;
        void Flush()
        {
            if (word.Length > 0)
            {
                words.Add(new WordTiming(word.ToString(), offset + start, offset + end, 0));
                word.Clear();
            }
        }

        for (var i = 0; i < tokens.Length; i++)
        {
            var piece = tokens[i];
            if (piece.Length == 0)
            {
                continue;
            }

            var time = float.IsFinite(starts[i]) ? Math.Clamp(starts[i], start, length) : end;
            if (char.IsWhiteSpace(piece[0]))
            {
                Flush();
                piece = piece.TrimStart();
            }

            if (piece.Length == 0)
            {
                continue;
            }

            if (word.Length == 0)
            {
                start = time;
                end = time;
            }

            word.Append(piece);
            var duration = float.IsFinite(durations[i]) ? Math.Max(0, durations[i]) : 0;
            end = Math.Max(end, Math.Min(time + duration, length));
        }

        Flush();
        return words;
    }

    private static OfflineRecognizer Create(VoiceOptions options, string provider)
    {
        var config = new OfflineRecognizerConfig { DecodingMethod = "greedy_search" };
        config.ModelConfig.ModelType = "whisper";
        config.ModelConfig.NumThreads = options.NumThreads;
        config.ModelConfig.Provider = provider;
        config.ModelConfig.Whisper = new OfflineWhisperModelConfig
        {
            Language = "fr",
            Task = "transcribe",
            EnableTokenTimestamps = 1,
            Encoder = options.Path($"{ModelId}/turbo-encoder.int8.onnx"),
            Decoder = options.Path($"{ModelId}/turbo-decoder.int8.onnx"),
        };
        config.ModelConfig.Tokens = options.Path($"{ModelId}/turbo-tokens.txt");
        if (!File.Exists(config.ModelConfig.Whisper.Encoder) || !File.Exists(config.ModelConfig.Whisper.Decoder) ||
            !File.Exists(config.ModelConfig.Tokens))
        {
            throw new NotSupportedException($"French transcription requires the {ModelId} model.");
        }

        return new OfflineRecognizer(config);
    }

    public void Dispose()
    {
        if (_recognizer.IsValueCreated)
        {
            _recognizer.Value.Dispose();
        }
    }
}
