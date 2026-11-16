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

    /// <summary>Provider string for sherpa-onnx configs.</summary>
    public string SherpaProvider => Name;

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

    /// <summary>CUDA is usable when the provider library and its CUDA/cuDNN dependencies load.</summary>
    private static bool ProbeCuda(out string error)
    {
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
