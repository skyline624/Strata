using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;

namespace ServeurIa.Modules.Audio;

/// <summary>A speech model a caller can name, with what it can do. <see cref="SampleRate"/> is what the engine is asked for.</summary>
public sealed record SpeechModel(string Id, string EngineId, uint SampleRate, bool Cloning, bool BuiltinVoices, bool Instructions, bool Speed);

/// <summary>Where a synthesis goes: the model, and the manifest model the scheduler should load (null: the engine's own choice).</summary>
public sealed record SpeechRoute(SpeechModel Model, string? ModelId);

/// <summary>
/// Maps the <c>model</c> of a speech request to its engine. Public models are the speech families of the manifests of the audio
/// engines the active profile allows; a Qwen3-TTS model id (any variant) means <c>qwen3-tts</c>. An absent or unknown model means
/// <c>qwen3-tts</c> too, so clients that send any id (OpenAI clients send <c>tts-1</c>) keep working.
/// </summary>
public sealed class SpeechModels(IEngineCatalog catalog, IProfileService profiles)
{
    /// <summary>The engine of everything that is not synthesis (transcription, diarization, voice embeddings), and of the default model.</summary>
    public const string VoiceEngineId = "voice";

    public const string ModuleId = "audio";

    public static readonly SpeechModel Qwen = new("qwen3-tts", VoiceEngineId, 24000, Cloning: true, BuiltinVoices: true, Instructions: true, Speed: true);

    public static readonly SpeechModel Drama = new("drama-3", "drama", 44100, Cloning: true, BuiltinVoices: false, Instructions: false, Speed: false);

    private static readonly SpeechModel[] Known = [Qwen, Drama];

    /// <summary>The models on offer, the default (<c>qwen3-tts</c>) first.</summary>
    public async Task<IReadOnlyList<SpeechModel>> ListAsync(CancellationToken ct) =>
        [.. (await AvailableAsync(ct)).Select(a => a.Model).OrderBy(m => Array.IndexOf(Known, m))];

    /// <param name="model">The requested model; null or unknown means the default one.</param>
    public async Task<SpeechRoute> ResolveAsync(string? model, CancellationToken ct)
    {
        var wanted = Known.FirstOrDefault(k => model is not null && model.StartsWith(k.Id, StringComparison.OrdinalIgnoreCase)) ?? Qwen;
        if (wanted == Qwen)
        {
            // Today's behavior: no check, the scheduler says so when the voice engine cannot run.
            return new SpeechRoute(Qwen, null);
        }

        return (await AvailableAsync(ct)).FirstOrDefault(a => a.Model == wanted) is { } found
            ? found
            : throw new AudioException(503, $"The speech model '{wanted.Id}' is not available: engine '{wanted.EngineId}' is not installed, or the active profile does not allow it.");
    }

    private async Task<IReadOnlyList<SpeechRoute>> AvailableAsync(CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(ModuleId))
        {
            throw new AudioException(503, "The Audio module is disabled.");
        }

        var profile = await profiles.GetActiveAsync(ct);
        var routes = new List<SpeechRoute>();
        foreach (var engine in catalog.All.Where(e => e.Module == ModuleId
            && (e.Requirements.Gpus.Min == 0
                || profile.AllowedEngines.Values.Any(v => v.Contains(Profile.Wildcard) || v.Contains(e.Id)))))
        {
            foreach (var known in Known.Where(k => k.EngineId == engine.Id && engine.Models.Any(m => m.Id.StartsWith(k.Id, StringComparison.Ordinal))))
            {
                // Qwen3-TTS declares one model per variant under the one public id; a model declared under exactly the public id is loaded by it.
                routes.Add(new SpeechRoute(known, engine.Models.Any(m => m.Id == known.Id) ? known.Id : null));
            }
        }

        return routes;
    }
}
