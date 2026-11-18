using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using ServeurIa.Engines.Voice.Audio;

namespace ServeurIa.Engines.Voice.Tests;

/// <summary>Where the models and the test recordings are, and how in-process services are built for the model tests.</summary>
internal static class Models
{
    private static readonly string[] Required =
    [
        "parakeet-tdt-0.6b-v3-int8/encoder-model.int8.onnx",
        "3dspeaker-eres2net-base-sv-zh-cn-16k/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        "pyannote-segmentation-3-0/model.onnx",
        "qwen3-tts-1.7b-customvoice/cuda_fp16/talker_cache.onnx.data",
        "qwen3-tts-1.7b-customvoice-tokenizer/config.json",
    ];

    public static string RepoRoot
    {
        get
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "ServeurIa.slnx")))
            {
                dir = dir.Parent;
            }

            return dir?.FullName ?? throw new InvalidOperationException("ServeurIa.slnx not found above the test binaries");
        }
    }

    public static string? ModelsDir => Environment.GetEnvironmentVariable("SERVEURIA_MODELS_DIR") is { Length: > 0 } d ? d : null;

    /// <summary>Folder with the recordings (<c>0-four-speakers-zh.wav</c>, <c>2-two-speakers-en.wav</c>, <c>3-two-speakers-en.wav</c>).</summary>
    public static string? AudioDir => Environment.GetEnvironmentVariable("VOICE_TEST_AUDIO_DIR") is { Length: > 0 } d ? d : null;

    /// <summary>The ONNX provider of the tests: CPU unless VOICE_ONNX_PROVIDER says otherwise.</summary>
    public static string Provider => Environment.GetEnvironmentVariable("VOICE_ONNX_PROVIDER") is { Length: > 0 } p ? p : "cpu";

    /// <summary>Why the model tests cannot run, or null when they can.</summary>
    public static string? SkipReason
    {
        get
        {
            if (ModelsDir is null || AudioDir is null)
            {
                return "set SERVEURIA_MODELS_DIR (see scripts/fetch-models.sh) and VOICE_TEST_AUDIO_DIR to run the model tests";
            }

            var missing = Required.Where(f => !File.Exists(Path.Combine(ModelsDir, f))).ToList();
            return missing.Count > 0 ? $"models missing in {ModelsDir}: {string.Join(", ", missing)}" : null;
        }
    }

    public static bool HasQwenClone => ModelsDir is { } d && File.Exists(Path.Combine(d, "qwen3-tts-1.7b-base/cuda_fp16/talker_cache.onnx.data"));

    public static string Audio(string name) => Path.Combine(AudioDir!, name);

    public static IOptions<VoiceOptions> Options() => Microsoft.Extensions.Options.Options.Create(
        VoiceOptions.FromEnvironment(k => k == "VOICE_ONNX_PROVIDER" ? Provider : Environment.GetEnvironmentVariable(k)));

    public static OnnxRuntimeSelector Selector(IOptions<VoiceOptions> options) => new(options, NullLogger<OnnxRuntimeSelector>.Instance);

    public static Task<float[]> LoadAsync(string file, int rate, IOptions<VoiceOptions> options) =>
        new AudioLoader(options).LoadAsync(
            new ServeurIa.Contracts.Audio.V1.AudioInput { Path = file },
            rate,
            CancellationToken.None);

    /// <summary>The engine's own build output, for the tests that run it as a process.</summary>
    public static string EngineDll
    {
        get
        {
            var tfm = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar));
            return Path.Combine(RepoRoot, "modules", "audio", "engines", "voice", "ServeurIa.Engines.Voice", "bin", tfm.Parent!.Name, tfm.Name, "ServeurIa.Engines.Voice.dll");
        }
    }

    public static string ManifestPath => Path.Combine(RepoRoot, "modules", "audio", "engines", "voice", "ServeurIa.Engines.Voice", "engine.yaml");
}

/// <summary>A <see cref="FactAttribute"/> that skips itself when the models or the recordings are not on this machine.</summary>
public sealed class ModelsFactAttribute : FactAttribute
{
    public ModelsFactAttribute() => Skip = Models.SkipReason;
}

/// <summary>Theory flavour of <see cref="ModelsFactAttribute"/>.</summary>
public sealed class ModelsTheoryAttribute : TheoryAttribute
{
    public ModelsTheoryAttribute() => Skip = Models.SkipReason;
}
