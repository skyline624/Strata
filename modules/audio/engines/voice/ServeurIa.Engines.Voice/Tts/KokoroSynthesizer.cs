using System.Collections.Concurrent;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using SherpaOnnx;

namespace ServeurIa.Engines.Voice.Tts;

/// <summary>
/// Kokoro (82M, non-autoregressive) through sherpa-onnx: one ONNX pass per sentence. Preset voices only, no cloning.
/// sherpa keeps the espeak-ng voice and the lexicon per <see cref="OfflineTts"/> instance, so one instance is built per
/// language, on first use.
/// </summary>
public sealed class KokoroSynthesizer(IOptions<VoiceOptions> options, OnnxRuntimeSelector onnx, ILogger<KokoroSynthesizer> logger) : IDisposable
{
    public const int SampleRate = 24000;
    public const string ModelId = "kokoro-multi-lang-v1_0";

    private readonly ConcurrentDictionary<string, Lazy<OfflineTts>> _engines = new();
    private readonly Lock _generate = new(); // the native generate call is not guaranteed reentrant

    private string Dir => options.Value.Path(options.Value.KokoroDir);

    private static readonly string[] Files = ["model.onnx", "voices.bin", "tokens.txt", "espeak-ng-data/phondata"];

    public IEnumerable<string> RequiredFiles => Files.Select(f => Path.Combine(Dir, f));

    public void Load() => _ = Engine(KokoroVoice.Resolve("", "en"));

    /// <summary>Synthesizes one sentence to mono float samples at 24 kHz.</summary>
    public float[] Generate(KokoroVoice voice, string text, float speed)
    {
        var engine = Engine(voice);
        lock (_generate)
        {
            var audio = engine.Generate(text, speed, voice.SpeakerId);
            try
            {
                return [.. audio.Samples];
            }
            finally
            {
                audio.Dispose();
            }
        }
    }

    public void Dispose()
    {
        foreach (var engine in _engines.Values.Where(l => l.IsValueCreated))
        {
            engine.Value.Dispose();
        }

        _engines.Clear();
    }

    private OfflineTts Engine(KokoroVoice voice)
    {
        // An unknown espeak voice makes the native library abort the whole process: check the file first.
        var langDir = Path.Combine(Dir, "espeak-ng-data", "lang");
        if (!Directory.EnumerateFiles(langDir, "*", SearchOption.AllDirectories).Any(f => Path.GetFileName(f).Equals(voice.Espeak, StringComparison.OrdinalIgnoreCase)))
        {
            throw new NotSupportedException($"espeak-ng voice '{voice.Espeak}' is missing from {Dir}/espeak-ng-data/lang (voice {voice.Id})");
        }

        var chinese = voice.Language == "zh";
        return _engines.GetOrAdd(voice.Espeak, _ => new Lazy<OfflineTts>(() => Build(voice.Espeak, chinese), LazyThreadSafetyMode.ExecutionAndPublication)).Value;
    }

    private OfflineTts Build(string espeak, bool chinese)
    {
        var config = new OfflineTtsConfig();
        config.Model.Kokoro.Model = Path.Combine(Dir, "model.onnx");
        config.Model.Kokoro.Voices = Path.Combine(Dir, "voices.bin");
        config.Model.Kokoro.Tokens = Path.Combine(Dir, "tokens.txt");
        config.Model.Kokoro.DataDir = Path.Combine(Dir, "espeak-ng-data");
        config.Model.Kokoro.Lang = espeak;

        // Mandarin needs the lexicon and the jieba dictionary (without them hanzi are out of vocabulary: silent audio);
        // other languages get an empty lexicon so espeak-ng phonemizes every word.
        config.Model.Kokoro.Lexicon = chinese ? Path.Combine(Dir, "lexicon-zh.txt") : "";
        config.Model.Kokoro.DictDir = chinese ? Path.Combine(Dir, "dict") : "";
        config.Model.NumThreads = options.Value.NumThreads;
        config.Model.Provider = onnx.SherpaProvider;
        config.Model.Debug = 0;

        var tts = new OfflineTts(config);
        logger.LogInformation("Kokoro loaded for espeak voice {Voice} ({Provider}, {Speakers} speakers)", espeak, onnx.Name, tts.NumSpeakers);
        return tts;
    }
}
