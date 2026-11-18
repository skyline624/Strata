using Microsoft.Extensions.Logging;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Engine.Sdk;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Speakers;

namespace ServeurIa.Engines.Voice;

/// <summary>
/// Warms up transcription and speaker identification. Qwen3-TTS loads on the first speech request.
/// </summary>
public sealed class VoiceStartup(
    EngineStateTracker state,
    OnnxRuntimeSelector onnx,
    Transcriber transcriber,
    Diarizer diarizer,
    ILogger<VoiceStartup> logger)
{
    private const ulong Mib = 1024 * 1024;

    public void Run()
    {
        try
        {
            var missing = transcriber.RequiredFiles.Concat(diarizer.RequiredFiles).Where(f => !File.Exists(f)).ToList();
            if (missing.Count > 0)
            {
                throw new FileNotFoundException("missing model files: " + string.Join(", ", missing));
            }

            transcriber.Load();
            diarizer.Load();

            var vram = onnx.UseCuda;
            state.SetModels(
            [
                new LoadedModel { Id = Transcriber.ModelId, VramBytes = vram ? 1900 * Mib : 0 },
                new LoadedModel { Id = VoiceEmbedder.ModelId, VramBytes = 0 },
            ]);
            state.SetGpus(vram ? [new GpuUsage { Index = 0, VramUsedBytes = 1900 * Mib }] : []);
            state.SetReady($"models loaded, onnx provider {onnx.Name}");
        }
        catch (Exception e)
        {
            logger.LogError(e, "voice engine failed to start");
            state.SetFailed(e.Message);
        }
    }
}
