using Microsoft.EntityFrameworkCore;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>Speech synthesis for the OpenAI-compatible route and the MCP <c>speak</c> tool.</summary>
public sealed class SpeechService(AudioEngineClient engine, BrainDbContext db, ICurrentAccount current)
{
    public const int MaxInputChars = 4096;

    public const int DefaultSampleRate = 24000;

    /// <summary><paramref name="voice"/> is a built-in id, or <c>ref:&lt;id&gt;</c> for one of the account's reference voices.</summary>
    public async Task<SynthesizeRequest> BuildRequestAsync(string? input, string? voice, string? language, float? speed, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(input) || input.Length > MaxInputChars)
        {
            throw new AudioException(400, $"'input' must hold 1 to {MaxInputChars} characters.");
        }

        var request = new SynthesizeRequest { Text = input, Speed = speed ?? 1f, Language = language ?? "", SampleRate = DefaultSampleRate };
        voice ??= "";
        if (!voice.StartsWith("ref:", StringComparison.Ordinal))
        {
            request.Voice = voice;
            return request;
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

        return request;
    }

    public IAsyncEnumerable<AudioChunk> StreamAsync(SynthesizeRequest request, CancellationToken ct) =>
        engine.SynthesizeAsync(current.AccountId!.Value, request, ct);

    /// <summary>The whole utterance as a WAV file (header and PCM): the header carries the length, so the audio is complete first.</summary>
    public async Task<byte[]> WavAsync(SynthesizeRequest request, CancellationToken ct)
    {
        using var pcm = new MemoryStream();
        var sampleRate = DefaultSampleRate;
        await foreach (var chunk in StreamAsync(request, ct))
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
