using Microsoft.EntityFrameworkCore;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>A validated speech request and where it goes.</summary>
public sealed record SpeechPlan(SpeechRoute Route, SynthesizeRequest Request);

/// <summary>Speech synthesis for the OpenAI-compatible route and the MCP <c>speak</c> tool.</summary>
public sealed class SpeechService(AudioEngineClient engine, SpeechModels models, BrainDbContext db, ICurrentAccount current)
{
    public const int MaxInputChars = 4096;

    /// <summary>
    /// <paramref name="voice"/> is a built-in id, or <c>ref:&lt;id&gt;</c> for one of the account's reference voices.
    /// Qwen3-TTS: built-in voices and VoiceDesign (<paramref name="instructions"/>). Drama 3: <c>ref:&lt;id&gt;</c>, or empty or
    /// <c>drama-3</c> for its default voice; no instructions, and a <paramref name="speed"/> other than 1 is refused rather than ignored.
    /// </summary>
    public async Task<SpeechPlan> PlanAsync(string? model, string? input, string? voice, string? language, float? speed, string? instructions, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(input) || input.Length > MaxInputChars)
        {
            throw new AudioException(400, $"'input' must hold 1 to {MaxInputChars} characters.");
        }

        var route = await models.ResolveAsync(model, ct);
        var request = new SynthesizeRequest { Text = input, Speed = speed ?? 1f, Language = language ?? "", SampleRate = route.Model.SampleRate };
        voice ??= "";
        if (route.Model.Instructions)
        {
            if ((voice == "qwen3-voice-design") != !string.IsNullOrWhiteSpace(instructions) || instructions?.Length > 2000)
            {
                throw new AudioException(400, "VoiceDesign requires a voice description of 1 to 2000 characters.");
            }
        }
        else if (!string.IsNullOrWhiteSpace(instructions))
        {
            throw new AudioException(400, $"'instructions' is not supported by {route.Model.Id}.");
        }

        if (!route.Model.Speed && request.Speed != 1f)
        {
            throw new AudioException(400, $"'speed' is not supported by {route.Model.Id}: leave it out or use 1.");
        }

        if (!route.Model.BuiltinVoices && voice.Length > 0 && voice != route.Model.Id && !voice.StartsWith("ref:", StringComparison.Ordinal))
        {
            throw new AudioException(400, $"Voice '{voice}' is not available with {route.Model.Id}: use 'ref:<id>' (a reference voice of the account) or '{route.Model.Id}' for its default voice.");
        }

        request.Instructions = instructions?.Trim() ?? "";
        if (!voice.StartsWith("ref:", StringComparison.Ordinal))
        {
            request.Voice = voice == route.Model.Id && !route.Model.BuiltinVoices ? "" : voice;
            return new SpeechPlan(route, request);
        }

        if (!Guid.TryParse(voice.AsSpan(4), out var id) || await db.Set<ReferenceVoice>().FirstOrDefaultAsync(v => v.Id == id, ct) is not { } reference)
        {
            throw new AudioException(404, "Reference voice not found.");
        }

        request.ReferenceAudio = new AudioInput { Path = reference.FilePath };
        request.ReferenceText = reference.Text;
        if (request.Language.Length == 0)
        {
            request.Language = reference.Language;
        }

        return new SpeechPlan(route, request);
    }

    public IAsyncEnumerable<AudioChunk> StreamAsync(SpeechPlan plan, CancellationToken ct) =>
        engine.SynthesizeAsync(current.AccountId!.Value, plan.Route, plan.Request, ct);

    /// <summary>The whole utterance as a WAV file (header and PCM): the header carries the length, so the audio is complete first.</summary>
    public async Task<byte[]> WavAsync(SpeechPlan plan, CancellationToken ct)
    {
        using var pcm = new MemoryStream();
        var sampleRate = (int)plan.Request.SampleRate;
        await foreach (var chunk in StreamAsync(plan, ct))
        {
            sampleRate = chunk.SampleRate > 0 ? (int)chunk.SampleRate : sampleRate;
            chunk.PcmS16Le.WriteTo(pcm);
        }

        var wav = new byte[44 + pcm.Length];
        Wav.Header((int)pcm.Length, sampleRate).CopyTo(wav, 0);
        pcm.GetBuffer().AsSpan(0, (int)pcm.Length).CopyTo(wav.AsSpan(44));
        return wav;
    }
}
