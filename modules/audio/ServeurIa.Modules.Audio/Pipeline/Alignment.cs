namespace ServeurIa.Modules.Audio.Pipeline;

public sealed record TimedWord(string Text, double Start, double End, float Confidence = 0);

public sealed record SpeakerSegment(string Speaker, double Start, double End);

/// <summary>A run of words by one speaker. <see cref="Speaker"/> is a diarization label (<c>SPEAKER_00</c>) or null when unknown.</summary>
public sealed record Turn(string? Speaker, double Start, double End, string Text, IReadOnlyList<TimedWord> Words);

/// <summary>Word to speaker attribution and turn grouping (port of the former <c>alignment.py</c>).</summary>
public static class Alignment
{
    public static double Overlap(double aStart, double aEnd, double bStart, double bEnd) =>
        Math.Max(0.0, Math.Min(aEnd, bEnd) - Math.Max(aStart, bStart));

    /// <summary>
    /// The speaker whose segment overlaps the word most; on a tie the segment starting first, then the lowest label,
    /// so the result does not depend on the order of <paramref name="segments"/>. A word no segment overlaps
    /// keeps the previous speaker (continuity across a gap in diarization), or null when there is none.
    /// </summary>
    public static string? AssignSpeaker(TimedWord word, IEnumerable<SpeakerSegment> segments, string? previous)
    {
        var ordered = segments.OrderBy(s => s.Start).ThenBy(s => s.End).ThenBy(s => s.Speaker, StringComparer.Ordinal).ToList();
        string? best = null;
        var bestOverlap = 0.0;
        foreach (var segment in ordered)
        {
            var overlap = Overlap(word.Start, word.End, segment.Start, segment.End);
            if (overlap > bestOverlap)
            {
                bestOverlap = overlap;
                best = segment.Speaker;
            }
        }

        if (best is not null)
        {
            return best;
        }

        // A zero-length word overlaps nothing: test whether its point lies inside a segment.
        if (word.Start == word.End)
        {
            var containing = ordered.FirstOrDefault(s => s.Start <= word.Start && word.Start <= s.End);
            if (containing is not null)
            {
                return containing.Speaker;
            }
        }

        return previous;
    }

    /// <summary>
    /// A new turn starts when the speaker changes or the silence between two words exceeds <paramref name="turnGapSeconds"/>.
    /// <paramref name="words"/> must be in chronological order (what the engine produces).
    /// </summary>
    public static List<Turn> GroupIntoTurns(IReadOnlyList<TimedWord> words, IReadOnlyList<SpeakerSegment> segments, double turnGapSeconds = 1.0)
    {
        var turns = new List<Turn>();
        var current = new List<TimedWord>();
        string? currentSpeaker = null;
        string? previousSpeaker = null;
        double? previousEnd = null;

        void Flush()
        {
            if (current.Count == 0)
            {
                return;
            }

            // Empty tokens would leave a double space in the text.
            turns.Add(new Turn(
                currentSpeaker,
                current[0].Start,
                current[^1].End,
                string.Join(' ', current.Where(w => w.Text.Length > 0).Select(w => w.Text)),
                current.ToArray()));
        }

        foreach (var word in words)
        {
            var speaker = AssignSpeaker(word, segments, previousSpeaker);
            var gap = previousEnd is null ? 0.0 : word.Start - previousEnd.Value;
            if (current.Count > 0 && (speaker != currentSpeaker || gap > turnGapSeconds))
            {
                Flush();
                current = [];
            }

            if (current.Count == 0)
            {
                currentSpeaker = speaker;
            }

            current.Add(word);
            previousSpeaker = speaker;
            previousEnd = word.End;
        }

        Flush();
        return turns;
    }
}
