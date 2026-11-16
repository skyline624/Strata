namespace ServeurIa.Engines.Voice.Tts;

/// <summary>A preset voice of kokoro-multi-lang-v1_0: its sherpa-onnx speaker id and the espeak-ng voice that phonemizes its language.</summary>
public sealed record KokoroVoice(string Id, int SpeakerId, string Language, string Espeak)
{
    /// <summary>The voice used when a request gives a language and no voice.</summary>
    private static readonly Dictionary<string, string> LanguageDefaults = new(StringComparer.OrdinalIgnoreCase)
    {
        ["en"] = "af_heart",
        ["en-gb"] = "bf_emma",
        ["es"] = "ef_dora",
        ["fr"] = "ff_siwis",
        ["hi"] = "hf_alpha",
        ["it"] = "if_sara",
        ["ja"] = "jf_alpha",
        ["pt"] = "pf_dora",
        ["zh"] = "zf_xiaoxiao",
    };

    // Speaker order of the model's voices.bin (sherpa-onnx docs, kokoro v1.0).
    private static readonly string[] Names =
    [
        "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa",
        "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
        "ef_dora", "em_alex", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara", "im_nicola",
        "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo", "pf_dora", "pm_alex", "pm_santa",
        "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang",
    ];

    public static IReadOnlyList<KokoroVoice> All { get; } = [.. Names.Select((name, sid) => FromName(name, sid))];

    /// <summary>Finds a voice by id, or the default voice of <paramref name="language"/> (English when empty).</summary>
    public static KokoroVoice Resolve(string voice, string language)
    {
        if (voice.Length > 0)
        {
            return All.FirstOrDefault(v => v.Id.Equals(voice, StringComparison.OrdinalIgnoreCase))
                ?? throw new ArgumentException($"unknown Kokoro voice '{voice}'");
        }

        var key = language.Length == 0 ? "en" : language;
        if (!LanguageDefaults.TryGetValue(key, out var id) && !LanguageDefaults.TryGetValue(key.Split('-')[0], out id))
        {
            throw new ArgumentException($"no Kokoro voice for language '{language}'");
        }

        return All.First(v => v.Id == id);
    }

    private static KokoroVoice FromName(string name, int sid)
    {
        var (language, espeak) = name[0] switch
        {
            'a' => ("en", "en-us"),
            'b' => ("en-gb", "en-gb-x-rp"),
            'e' => ("es", "es"),
            'f' => ("fr", "fr"),
            'h' => ("hi", "hi"),
            'i' => ("it", "it"),
            'j' => ("ja", "ja"),
            'p' => ("pt", "pt-br"),
            _ => ("zh", "cmn"),
        };
        return new KokoroVoice(name, sid, language, espeak);
    }
}
