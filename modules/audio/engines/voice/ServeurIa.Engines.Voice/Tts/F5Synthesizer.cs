using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace ServeurIa.Engines.Voice.Tts;

/// <summary>
/// Zero-shot voice cloning with F5-TTS, from the three ONNX graphs of the DakeQQ/F5-TTS-ONNX export
/// (<c>F5_Preprocess</c>, <c>F5_Transformer</c> = one denoising step, <c>F5_Decode</c> = Vocos vocoder) and the
/// character vocabulary of the checkpoint. One export per language, in <c>{ModelsDir}/f5-tts-{language}</c>.
/// </summary>
public sealed class F5Synthesizer(IOptions<VoiceOptions> options, OnnxRuntimeSelector onnx, ILogger<F5Synthesizer> logger) : IDisposable
{
    public const string ModelPrefix = "f5-tts-";

    /// <summary>The reference clip is encoded with the text; beyond this the combined length hurts quality.</summary>
    public const double MaxReferenceSeconds = 20;

    /// <summary>Each resident export holds ~1.5 GB: keep at most this many, evict the least recently used.</summary>
    private const int ResidentLanguages = 2;

    private static readonly string[] Files = ["F5_Preprocess.onnx", "F5_Transformer.onnx", "F5_Decode.onnx", "vocab.txt"];

    private readonly LruCache<F5Engine> _engines = new(ResidentLanguages);

    /// <summary>Languages whose export is present on disk (the language is the folder suffix).</summary>
    public IReadOnlyList<string> Languages =>
        !Directory.Exists(options.Value.ModelsDir)
            ? []
            : [.. Directory.EnumerateDirectories(options.Value.ModelsDir, options.Value.F5DirPrefix + "*")
                .Where(d => Files.All(f => File.Exists(Path.Combine(d, f))))
                .Select(d => Path.GetFileName(d)[options.Value.F5DirPrefix.Length..])
                .Order()];

    /// <param name="reference">Mono 24 kHz clip of the voice to clone.</param>
    /// <param name="referenceText">Exact transcript of <paramref name="reference"/>.</param>
    /// <returns>Mono 24 kHz samples of <paramref name="text"/> spoken in the reference voice.</returns>
    public float[] Synthesize(string language, float[] reference, string referenceText, string text, CancellationToken ct)
    {
        if (reference.Length > MaxReferenceSeconds * Synthesizer.NativeRate)
        {
            throw new ArgumentException($"reference clip is longer than {MaxReferenceSeconds:F0}s (5 to 12 s works best)");
        }

        if (!Languages.Contains(language))
        {
            throw new NotSupportedException($"no F5-TTS export for language '{language}' (available: {string.Join(", ", Languages)})");
        }

        var engine = _engines.GetOrLoad(language, () => Load(language));
        lock (engine)
        {
            return engine.Run(reference, referenceText, text, ct);
        }
    }

    public void Dispose() => _engines.Dispose();

    private F5Engine Load(string language)
    {
        var dir = Path.Combine(options.Value.ModelsDir, options.Value.F5DirPrefix + language);
        var engine = new F5Engine(dir, onnx);
        logger.LogInformation("F5-TTS {Language} loaded from {Dir} ({Provider})", language, dir, onnx.Name);
        return engine;
    }

    private sealed class F5Engine : IDisposable
    {
        /// <summary>Mel hop of the 24 kHz F5 front-end.</summary>
        private const int HopLength = 256;

        /// <summary>The exports are traced at 32 flow-matching steps; the transformer graph advances time itself.</summary>
        private const int NfeSteps = 32;

        private readonly InferenceSession _preprocess, _transformer, _decode;
        private readonly Dictionary<string, int> _vocabulary = [];

        public F5Engine(string dir, OnnxRuntimeSelector onnx)
        {
            _preprocess = new InferenceSession(Path.Combine(dir, "F5_Preprocess.onnx"), onnx.CreateSessionOptions());
            _transformer = new InferenceSession(Path.Combine(dir, "F5_Transformer.onnx"), onnx.CreateSessionOptions());
            _decode = new InferenceSession(Path.Combine(dir, "F5_Decode.onnx"), onnx.CreateSessionOptions());

            // One character per line, the line number is the id (the first line is the space character: do not trim).
            var lines = File.ReadAllText(Path.Combine(dir, "vocab.txt")).Split('\n');
            for (var i = 0; i < lines.Length; i++)
            {
                _vocabulary.TryAdd(lines[i].TrimEnd('\r'), i);
            }
        }

        public float[] Run(float[] reference, string referenceText, string text, CancellationToken ct)
        {
            referenceText = referenceText.TrimEnd() + " ";
            var referenceFrames = (reference.Length / HopLength) + 1;
            var generatedFrames = (int)(referenceFrames / (double)referenceText.Length * text.Length);

            var audio = new DenseTensor<short>(reference.Select(s => (short)(Math.Clamp(s, -1f, 1f) * 32767f)).ToArray(), [1, 1, reference.Length]);
            var ids = (referenceText + text).EnumerateRunes().Select(r => _vocabulary.GetValueOrDefault(r.ToString(), 0)).ToArray();

            using var prepared = _preprocess.Run(
            [
                NamedOnnxValue.CreateFromTensor("audio", audio),
                NamedOnnxValue.CreateFromTensor("text_ids", new DenseTensor<int>(ids, [1, ids.Length])),
                NamedOnnxValue.CreateFromTensor("max_duration", new DenseTensor<long>(new long[] { referenceFrames + generatedFrames }, [1])),
            ]);
            Tensor<float> Output(string name) => prepared.First(o => o.Name == name).AsTensor<float>();

            var noise = Output("noise");
            var timeStep = new DenseTensor<int>(new int[1], [1]);
            for (var step = 0; step < NfeSteps - 1; step++)
            {
                ct.ThrowIfCancellationRequested();
                using var stepped = _transformer.Run(
                [
                    NamedOnnxValue.CreateFromTensor("noise", noise),
                    NamedOnnxValue.CreateFromTensor("rope_cos_q", Output("rope_cos_q")),
                    NamedOnnxValue.CreateFromTensor("rope_sin_q", Output("rope_sin_q")),
                    NamedOnnxValue.CreateFromTensor("rope_cos_k", Output("rope_cos_k")),
                    NamedOnnxValue.CreateFromTensor("rope_sin_k", Output("rope_sin_k")),
                    NamedOnnxValue.CreateFromTensor("cat_mel_text", Output("cat_mel_text")),
                    NamedOnnxValue.CreateFromTensor("cat_mel_text_drop", Output("cat_mel_text_drop")),
                    NamedOnnxValue.CreateFromTensor("time_step.1", timeStep),
                ]);

                // The outputs die with `stepped`: copy what the next step needs.
                noise = Copy(stepped.First(o => o.Name == "denoised").AsTensor<float>());
                timeStep = new DenseTensor<int>(stepped.First(o => o.Name == "time_step").AsTensor<int>().ToArray(), [1]);
            }

            using var decoded = _decode.Run(
            [
                NamedOnnxValue.CreateFromTensor("denoised", noise),
                NamedOnnxValue.CreateFromTensor("ref_signal_len", prepared.First(o => o.Name == "ref_signal_len").AsTensor<long>()),
            ]);
            return [.. decoded[0].AsTensor<short>().ToArray().Select(s => s / 32768f)];
        }

        public void Dispose()
        {
            _preprocess.Dispose();
            _transformer.Dispose();
            _decode.Dispose();
        }

        private static DenseTensor<float> Copy(Tensor<float> tensor) => new(tensor.ToArray(), tensor.Dimensions.ToArray());
    }
}
