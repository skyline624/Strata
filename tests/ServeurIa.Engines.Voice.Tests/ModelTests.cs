using Microsoft.Extensions.Logging.Abstractions;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;

namespace ServeurIa.Engines.Voice.Tests;

/// <summary>Real models, in process. Run on CPU unless VOICE_ONNX_PROVIDER says otherwise. Skipped without the models.</summary>
[Trait("Category", "Models")]
public sealed class ModelTests : IDisposable
{
    private readonly Microsoft.Extensions.Options.IOptions<VoiceOptions> _options = Models.Options();
    private readonly OnnxRuntimeSelector _onnx;
    private readonly List<IDisposable> _disposables = [];

    public ModelTests() => _onnx = Models.Selector(_options);

    [ModelsFact]
    public async Task TranscribesEnglishSpeechWithGrowingWordTimes()
    {
        var transcriber = Own(new Transcriber(_options, _onnx, NullLogger<Transcriber>.Instance));
        var samples = await Models.LoadAsync(Models.Audio("3-two-speakers-en.wav"), Transcriber.SampleRate, _options);
        var progress = new List<(int Done, int Total)>();

        var result = transcriber.Transcribe(samples, (d, t) => progress.Add((d, t)), CancellationToken.None);

        Assert.False(string.IsNullOrWhiteSpace(result.Text));
        Assert.True(result.Words.Count >= 10, result.Text);
        Assert.Equal(result.Words.Count, result.Words.Count(w => w.End >= w.Start && w.Start >= 0));
        for (var i = 1; i < result.Words.Count; i++)
        {
            Assert.True(result.Words[i].Start >= result.Words[i - 1].Start, $"word {i} starts before word {i - 1}");
        }

        Assert.InRange(result.Words[^1].End, 1, result.DurationSeconds + 0.1);
        Assert.Equal(progress[^1].Total, progress[^1].Done);
    }

    [ModelsTheory]
    [InlineData("0-four-speakers-zh.wav", 4)]
    [InlineData("2-two-speakers-en.wav", 2)]
    [InlineData("3-two-speakers-en.wav", 2)]
    public async Task DiarizationFindsTheSpeakersOfTheRecording(string file, int expected)
    {
        var diarizer = DiarizerFor();
        var samples = await Models.LoadAsync(Models.Audio(file), VoiceEmbedder.SampleRate, _options);

        var result = diarizer.Diarize(samples, null, null, null, CancellationToken.None);

        Assert.Equal(expected, result.Turns.Select(t => t.Speaker).Distinct().Count());
        Assert.Equal(expected, result.Speakers.Count);
        Assert.All(result.Speakers, s => Assert.NotEmpty(s.Vector));
    }

    [ModelsFact]
    public async Task ASpeakerIsCloserToHimselfThanToTheOther()
    {
        var diarizer = DiarizerFor();
        var embedder = Own(new VoiceEmbedder(_options, NullLogger<VoiceEmbedder>.Instance));
        var samples = await Models.LoadAsync(Models.Audio("3-two-speakers-en.wav"), VoiceEmbedder.SampleRate, _options);
        var turns = diarizer.Diarize(samples, 2, null, null, CancellationToken.None).Turns;

        float[] Clip(SpeakerSpan t) => samples[(int)(t.Start * VoiceEmbedder.SampleRate)..(int)(t.End * VoiceEmbedder.SampleRate)];
        var bySpeaker = turns
            .Where(t => t.End - t.Start >= 1.5)
            .GroupBy(t => t.Speaker)
            .Where(g => g.Count() >= 2)
            .Select(g => g.OrderByDescending(t => t.End - t.Start).Take(2).Select(t => embedder.Embed(Clip(t))).ToList())
            .ToList();
        Assert.True(bySpeaker.Count >= 2, "need two speakers with two turns of 1.5 s each");

        var (a, b) = (bySpeaker[0], bySpeaker[1]);
        var same = Math.Min(VoiceEmbedder.Cosine(a[0], a[1]), VoiceEmbedder.Cosine(b[0], b[1]));
        var other = Math.Max(VoiceEmbedder.Cosine(a[0], b[0]), VoiceEmbedder.Cosine(a[1], b[1]));
        Assert.True(same > other, $"same-speaker {same:F3} must beat cross-speaker {other:F3}");
    }

    [ModelsFact]
    public async Task AVoiceEmbeddingHas512Values()
    {
        // The vector length voice prints are stored and compared in (the former pyannote registry used 256, so it cannot be imported).
        var embedder = Own(new VoiceEmbedder(_options, NullLogger<VoiceEmbedder>.Instance));
        var samples = await Models.LoadAsync(Models.Audio("3-two-speakers-en.wav"), VoiceEmbedder.SampleRate, _options);

        Assert.Equal(512, embedder.Embed(samples[..(5 * VoiceEmbedder.SampleRate)]).Length);
    }

    [ModelsFact]
    public void KokoroSpeaksSomething()
    {
        var kokoro = Own(new KokoroSynthesizer(_options, _onnx, NullLogger<KokoroSynthesizer>.Instance));

        var english = kokoro.Generate(KokoroVoice.Resolve("", "en"), "Hello, this is a test of the voice engine.", 1f);
        var french = kokoro.Generate(KokoroVoice.Resolve("", "fr"), "Bonjour, ceci est un essai.", 1f);

        foreach (var samples in new[] { english, french })
        {
            Assert.True(samples.Length > KokoroSynthesizer.SampleRate / 2, "less than half a second of audio");
            Assert.True(samples.Max(Math.Abs) > 0.01f, "silent audio");
        }
    }

    [ModelsFact]
    public void ClonesAReferenceVoiceAndTheResultIsIntelligible()
    {
        if (!Models.HasF5)
        {
            return; // optional download (1.4 GB, non-commercial licence)
        }

        var kokoro = Own(new KokoroSynthesizer(_options, _onnx, NullLogger<KokoroSynthesizer>.Instance));
        var f5 = Own(new F5Synthesizer(_options, _onnx, NullLogger<F5Synthesizer>.Instance));
        const string referenceText = "The quick brown fox jumps over the lazy dog.";
        var reference = kokoro.Generate(KokoroVoice.Resolve("af_bella", ""), referenceText, 1f);

        var cloned = f5.Synthesize("en", reference, referenceText, "Good morning everyone.", CancellationToken.None);

        Assert.True(cloned.Length > Synthesizer.NativeRate / 2);
        var transcriber = Own(new Transcriber(_options, _onnx, NullLogger<Transcriber>.Instance));
        var heard = transcriber.Transcribe(Pcm16k(cloned), null, CancellationToken.None).Text;
        Assert.Contains("morning", heard, StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose() => _disposables.ForEach(d => d.Dispose());

    private static float[] Pcm16k(float[] samples24k) => ServeurIa.Engines.Voice.Audio.Pcm.Resample(samples24k, Synthesizer.NativeRate, Transcriber.SampleRate);

    private Diarizer DiarizerFor()
    {
        var embedder = Own(new VoiceEmbedder(_options, NullLogger<VoiceEmbedder>.Instance));
        return Own(new Diarizer(_options, embedder, NullLogger<Diarizer>.Instance));
    }

    private T Own<T>(T disposable)
        where T : IDisposable
    {
        _disposables.Add(disposable);
        return disposable;
    }
}
