namespace ServeurIa.Engines.Voice;

/// <summary>Where the models live and how to run them. Read from the environment (see <see cref="FromEnvironment"/>).</summary>
public sealed class VoiceOptions
{
    /// <summary>Root of the models volume (<c>SERVEURIA_MODELS_DIR</c>). Each model sits in <c>{ModelsDir}/{model id}</c>.</summary>
    public string ModelsDir { get; set; } = "";

    /// <summary>Relative to <see cref="ModelsDir"/>: folder with nemo128.onnx, encoder, decoder_joint and vocab.txt.</summary>
    public string ParakeetDir { get; set; } = "parakeet-tdt-0.6b-v3-int8";

    /// <summary>Relative to <see cref="ModelsDir"/>: 3D-Speaker ERes2Net speaker embedding model.</summary>
    public string SpeakerEmbeddingModel { get; set; } =
        "3dspeaker-eres2net-base-sv-zh-cn-16k/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";

    /// <summary>Relative to <see cref="ModelsDir"/>: pyannote-3.0 segmentation model.</summary>
    public string SegmentationModel { get; set; } = "pyannote-segmentation-3-0/model.onnx";

    /// <summary>Relative to <see cref="ModelsDir"/>: sherpa-onnx Kokoro multi-language folder.</summary>
    public string KokoroDir { get; set; } = "kokoro-multi-lang-v1_0";

    /// <summary>Folders named <c>{F5DirPrefix}{language}</c> under <see cref="ModelsDir"/> hold one F5-TTS export per language.</summary>
    public string F5DirPrefix { get; set; } = "f5-tts-";

    /// <summary>ffmpeg executable used to decode <c>path</c> inputs (<c>VOICE_FFMPEG_PATH</c>).</summary>
    public string FfmpegPath { get; set; } = "ffmpeg";

    public OnnxProvider Provider { get; set; } = OnnxProvider.Auto;

    public int NumThreads { get; set; } = Math.Min(8, Environment.ProcessorCount);

    /// <summary>
    /// Speaker clustering threshold: higher merges more, fewer speakers. ERes2Net embeddings are far apart even for one voice:
    /// on the three VoxMind recordings 0.5 finds 7, 4 and 4 speakers (expected 4, 2, 2) and 0.95 finds 4, 2, 2.
    /// Calibrated on those three files only; send <c>num_speakers</c> when the count is known.
    /// </summary>
    public float ClusteringThreshold { get; set; } = 0.95f;

    public float MinDurationOn { get; set; } = 0.3f;

    public float MinDurationOff { get; set; } = 0.5f;

    public string Path(string relative) => System.IO.Path.Combine(ModelsDir, relative);

    /// <summary>Reads <c>SERVEURIA_MODELS_DIR</c>, <c>VOICE_ONNX_PROVIDER</c> (cuda|cpu|auto) and the optional <c>VOICE_*</c> overrides.</summary>
    public static VoiceOptions FromEnvironment(Func<string, string?> get)
    {
        var o = new VoiceOptions();
        string? v;
        if ((v = get("SERVEURIA_MODELS_DIR")) is { Length: > 0 })
        {
            o.ModelsDir = v;
        }

        if ((v = get("VOICE_ONNX_PROVIDER")) is { Length: > 0 })
        {
            o.Provider = Enum.TryParse<OnnxProvider>(v, ignoreCase: true, out var p) && Enum.IsDefined(p)
                ? p
                : throw new ArgumentException($"VOICE_ONNX_PROVIDER must be cuda, cpu or auto, got '{v}'");
        }

        if ((v = get("VOICE_NUM_THREADS")) is { Length: > 0 })
        {
            o.NumThreads = int.TryParse(v, out var n) && n > 0 ? n : throw new ArgumentException($"VOICE_NUM_THREADS must be a positive integer, got '{v}'");
        }

        if ((v = get("VOICE_CLUSTERING_THRESHOLD")) is { Length: > 0 })
        {
            o.ClusteringThreshold = float.TryParse(v, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var t) && t > 0
                ? t
                : throw new ArgumentException($"VOICE_CLUSTERING_THRESHOLD must be a positive number, got '{v}'");
        }

        if ((v = get("VOICE_FFMPEG_PATH")) is { Length: > 0 })
        {
            o.FfmpegPath = v;
        }

        if ((v = get("VOICE_PARAKEET_DIR")) is { Length: > 0 })
        {
            o.ParakeetDir = v;
        }

        if ((v = get("VOICE_SPEAKER_EMBEDDING_MODEL")) is { Length: > 0 })
        {
            o.SpeakerEmbeddingModel = v;
        }

        if ((v = get("VOICE_SEGMENTATION_MODEL")) is { Length: > 0 })
        {
            o.SegmentationModel = v;
        }

        if ((v = get("VOICE_KOKORO_DIR")) is { Length: > 0 })
        {
            o.KokoroDir = v;
        }

        if ((v = get("VOICE_F5_DIR_PREFIX")) is { Length: > 0 })
        {
            o.F5DirPrefix = v;
        }

        return o;
    }
}

public enum OnnxProvider
{
    Auto,
    Cuda,
    Cpu,
}
