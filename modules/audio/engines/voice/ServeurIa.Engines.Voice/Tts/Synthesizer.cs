using ServeurIa.Engines.Voice.Audio;

namespace ServeurIa.Engines.Voice.Tts;

/// <param name="Voice">Kokoro voice id; empty = default voice of <paramref name="Language"/>. Ignored when cloning.</param>
/// <param name="Reference">Mono 24 kHz reference clip: selects voice cloning (F5-TTS) instead of a preset voice.</param>
/// <param name="SampleRate">Output rate; 0 = the engine's native 24 kHz.</param>
public sealed record SynthesisRequest(string Text, string Voice, string Language, float Speed, float[]? Reference, string ReferenceText, int SampleRate);

public sealed record SynthesizedAudio(float[] Samples, int SampleRate);

public sealed record VoiceInfo(string Id, string Language, string Model, bool Cloning);

/// <summary>Text to speech: Kokoro preset voices by default, F5-TTS when a reference clip asks for cloning.</summary>
public sealed class Synthesizer(KokoroSynthesizer kokoro, F5Synthesizer f5)
{
    public const int NativeRate = 24000;

    /// <summary>Yields one audio piece per sentence, so the first sound leaves before the whole text is synthesized.</summary>
    public IEnumerable<SynthesizedAudio> Synthesize(SynthesisRequest request, CancellationToken ct)
    {
        var sentences = TtsText.Prepare(request.Text);
        if (sentences.Count == 0)
        {
            throw new ArgumentException("text is empty");
        }

        var rate = request.SampleRate == 0 ? NativeRate : request.SampleRate;
        Func<string, float[]> synthesize;
        if (request.Reference is { Length: > 0 })
        {
            if (string.IsNullOrWhiteSpace(request.ReferenceText))
            {
                throw new ArgumentException("reference_text is required for voice cloning");
            }

            var language = request.Language.Length == 0 ? "en" : request.Language.Split('-')[0];
            synthesize = sentence => f5.Synthesize(language, request.Reference, request.ReferenceText, sentence, ct);
        }
        else
        {
            var voice = KokoroVoice.Resolve(request.Voice, request.Language);
            var speed = request.Speed > 0 ? request.Speed : 1f;
            synthesize = sentence => kokoro.Generate(voice, sentence, speed);
        }

        foreach (var sentence in sentences)
        {
            ct.ThrowIfCancellationRequested();
            var samples = synthesize(sentence);
            if (samples.Length > 0)
            {
                yield return new SynthesizedAudio(Pcm.Resample(samples, NativeRate, rate), rate);
            }
        }
    }

    public IReadOnlyList<VoiceInfo> ListVoices() =>
    [
        .. KokoroVoice.All.Select(v => new VoiceInfo(v.Id, v.Language, KokoroSynthesizer.ModelId, Cloning: false)),
        .. f5.Languages.Select(l => new VoiceInfo($"f5-{l}", l, F5Synthesizer.ModelPrefix + l, Cloning: true)),
    ];
}
