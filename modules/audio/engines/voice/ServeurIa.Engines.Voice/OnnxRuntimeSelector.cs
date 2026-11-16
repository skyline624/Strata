using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Microsoft.ML.OnnxRuntime;

namespace ServeurIa.Engines.Voice;

/// <summary>
/// Decides once whether ONNX Runtime runs on CUDA or CPU, and builds matching options for the
/// managed sessions (Parakeet, F5) and the provider string sherpa-onnx expects.
/// </summary>
public sealed class OnnxRuntimeSelector
{
    private readonly int _threads;

    public OnnxRuntimeSelector(IOptions<VoiceOptions> options, ILogger<OnnxRuntimeSelector> logger)
    {
        _threads = options.Value.NumThreads;
        UseCuda = options.Value.Provider switch
        {
            OnnxProvider.Cpu => false,
            OnnxProvider.Cuda => ProbeCuda(out var error) ? true : throw new InvalidOperationException($"VOICE_ONNX_PROVIDER=cuda but CUDA is unavailable: {error}"),
            _ => ProbeCuda(out _),
        };
        logger.LogInformation("ONNX Runtime provider: {Provider} (requested {Requested})", Name, options.Value.Provider);
    }

    public bool UseCuda { get; }

    public string Name => UseCuda ? "cuda" : "cpu";

    /// <summary>Provider string for the sherpa-onnx models that gain from CUDA (Kokoro: about 3x faster on an RTX 3090).</summary>
    public string SherpaProvider => Name;

    /// <summary>
    /// Provider of the speaker models (segmentation, ERes2Net embeddings): always CPU. Measured on an RTX 3090 with an 8-core EPYC:
    /// diarization runs at 0.13 x real time on CPU and 0.27 on CUDA (ERes2Net sees a new input length per segment), at no VRAM.
    /// </summary>
    public const string SpeakerProvider = "cpu";

    public SessionOptions CreateSessionOptions()
    {
        var options = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
        if (UseCuda)
        {
            options.AppendExecutionProvider_CUDA(0);
        }
        else
        {
            options.IntraOpNumThreads = _threads;
        }

        return options;
    }

    /// <summary>The brain starts the engine with <c>CUDA_VISIBLE_DEVICES=</c> (empty) when it gives it no card.</summary>
    internal static bool HidesEveryDevice(string? cudaVisibleDevices) =>
        cudaVisibleDevices is not null && cudaVisibleDevices.Trim() is "" or "-1";

    /// <summary>CUDA is usable when a card is visible and the provider library and its CUDA/cuDNN dependencies load.</summary>
    private static bool ProbeCuda(out string error)
    {
        if (HidesEveryDevice(Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES")))
        {
            error = "CUDA_VISIBLE_DEVICES leaves no card to this engine";
            return false;
        }

        try
        {
            using var options = new SessionOptions();
            options.AppendExecutionProvider_CUDA(0);
            error = "";
            return true;
        }
        catch (Exception e) when (e is OnnxRuntimeException or DllNotFoundException or EntryPointNotFoundException)
        {
            error = e.Message;
            return false;
        }
    }
}
