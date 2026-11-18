namespace ServeurIa.Modules.Audio.Pipeline;

/// <summary>Voice matching knobs, bound from the <c>Audio</c> configuration section (env <c>SERVEURIA_Audio__Threshold</c>...).</summary>
public sealed class AudioOptions
{
    /// <summary>
    /// Minimum cosine similarity to accept a person. 0.55 for ERes2Net embeddings (the former pyannote system used 0.75):
    /// different voices stayed under 0.42 on the test recordings, the same voice has a median of 0.70 to 0.78. See docs/audio-calibration.md.
    /// </summary>
    public double Threshold { get; set; } = 0.55;

    /// <summary>Acceptance threshold used by the former pyannote Community-1 registry.</summary>
    public double PyannoteThreshold { get; set; } = 0.75;

    /// <summary>The best person must beat the runner-up by at least this much.</summary>
    public double Margin { get; set; } = 0.08;

    /// <summary>Speech needed (seconds) before a voice is compared or stored.</summary>
    public double MinSpeechSeconds { get; set; } = 3.0;

    public int MaxPrintsPerPerson { get; set; } = 5;

    /// <summary>Silence (seconds) between two words of the same speaker that starts a new turn.</summary>
    public double TurnGapSeconds { get; set; } = 1.0;

    /// <summary>Audio shorter than this (seconds, estimated) runs at interactive priority.</summary>
    public double InteractiveMaxSeconds { get; set; } = 300;

    /// <summary>Server folders whose files API callers (MCP <c>transcribe</c>) may name by path, besides each account's own media folder.</summary>
    public string[] MediaDirs { get; set; } = [];
}

public sealed record KnownPrint(string ModelId, float[] Vector);

public sealed record KnownPerson(Guid Id, IReadOnlyList<KnownPrint> Prints);

public sealed record SpeakerVoice(string Label, string ModelId, float[] Vector, double SpeechSeconds);

public sealed record SpeakerMatch(string Label, Guid PersonId, double Score);

public static class Recognition
{
    private const string PyannoteModel = "pyannote/speaker-diarization-community-1|pyannote4-centroids-v1";

    /// <summary>Cosine similarity; 0 when the vectors cannot be compared (length, zero norm).</summary>
    public static double Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length == 0 || a.Length != b.Length)
        {
            return 0;
        }

        double dot = 0, na = 0, nb = 0;
        for (var i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
        }

        return na < 1e-12 || nb < 1e-12 ? 0 : dot / Math.Sqrt(na * nb);
    }

    /// <summary>
    /// A speaker matches a person when the best cosine over that person's prints (same embedding model only) reaches the
    /// threshold and beats the best other person by the margin. Two speakers never take the same person: the higher score wins.
    /// </summary>
    public static List<SpeakerMatch> Recognize(IEnumerable<SpeakerVoice> speakers, IReadOnlyList<KnownPerson> people, AudioOptions options)
    {
        var candidates = new List<SpeakerMatch>();
        foreach (var speaker in speakers)
        {
            if (speaker.SpeechSeconds < options.MinSpeechSeconds || speaker.Vector.Length == 0)
            {
                continue;
            }

            var scores = people
                .Select(p => (p.Id, Score: p.Prints.Where(x => x.ModelId == speaker.ModelId).Select(x => Cosine(speaker.Vector, x.Vector)).DefaultIfEmpty(double.NegativeInfinity).Max()))
                .Where(x => !double.IsNegativeInfinity(x.Score))
                .OrderByDescending(x => x.Score)
                .ToList();
            if (scores.Count == 0)
            {
                continue;
            }

            var best = scores[0];
            var runnerUp = scores.Count > 1 ? scores[1].Score : double.NegativeInfinity;
            var threshold = speaker.ModelId == PyannoteModel ? options.PyannoteThreshold : options.Threshold;
            if (best.Score >= threshold && best.Score - runnerUp >= options.Margin)
            {
                candidates.Add(new SpeakerMatch(speaker.Label, best.Id, best.Score));
            }
        }

        var taken = new HashSet<Guid>();
        return [.. candidates.OrderByDescending(c => c.Score).Where(c => taken.Add(c.PersonId)).OrderBy(c => c.Label, StringComparer.Ordinal)];
    }
}
