using Microsoft.Extensions.Logging;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Engine.Sdk;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;

namespace ServeurIa.Engines.Voice;

/// <summary>
/// Loads the four core models (ASR, diarization, speaker embedding, Kokoro) in the background, then flips the
/// engine to READY. STARTING therefore means "still loading"; a missing or broken model gives FAILED with the reason.
/// F5-TTS is not part of it: it is large and only needed for cloning, so it loads on the first cloning request.
/// </summary>
public sealed class VoiceStartup(
    EngineStateTracker state,
    OnnxRuntimeSelector onnx,
    Transcriber transcriber,
    Diarizer diarizer,
    KokoroSynthesizer kokoro,
    ILogger<VoiceStartup> logger)
{
    // GPU footprint measured on an RTX 3090 (scripts/gpu-smoke.sh): 2.1 to 2.6 GiB for the card at READY, CUDA context included.
    // The split between Parakeet and Kokoro is an estimate. The speaker models run on CPU (see OnnxRuntimeSelector.SpeakerProvider).
    private const ulong Mib = 1024 * 1024;

    public void Run()
    {
        try
        {
            var missing = transcriber.RequiredFiles.Concat(diarizer.RequiredFiles).Concat(kokoro.RequiredFiles).Where(f => !File.Exists(f)).ToList();
            if (missing.Count > 0)
            {
                throw new FileNotFoundException("missing model files: " + string.Join(", ", missing));
            }

            transcriber.Load();
            diarizer.Load();
            kokoro.Load();

            var vram = onnx.UseCuda;
            state.SetModels(
            [
                new LoadedModel { Id = Transcriber.ModelId, VramBytes = vram ? 1900 * Mib : 0 },
                new LoadedModel { Id = VoiceEmbedder.ModelId, VramBytes = 0 },
                new LoadedModel { Id = KokoroSynthesizer.ModelId, VramBytes = vram ? 700 * Mib : 0 },
            ]);
            state.SetGpus(vram ? [new GpuUsage { Index = 0, VramUsedBytes = 2600 * Mib }] : []);
            state.SetReady($"models loaded, onnx provider {onnx.Name}");
        }
        catch (Exception e)
        {
            logger.LogError(e, "voice engine failed to start");
            state.SetFailed(e.Message);
        }
    }
}
