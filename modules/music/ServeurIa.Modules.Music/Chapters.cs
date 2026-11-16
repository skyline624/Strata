using System.Globalization;

namespace ServeurIa.Modules.Music;

/// <summary>One chapter of the assembled audio: when a track starts and its title.</summary>
public sealed record Chapter(Guid TrackId, double StartSeconds, string Title);

/// <summary>Limits of an assembly, and the chapters (start of a track = end of the previous one minus the fade).</summary>
public static class Chapters
{
    public const int MaxTracks = 60;
    public const double MaxFadeSeconds = 10;
    public const int MaxTitleLength = 200;

    /// <summary>The length of a track is read twice (library, then the normalised file).</summary>
    private const double Tolerance = 0.05;

    /// <summary>A cross-fade fits in every track, start and end: at most half of the shortest (no fade to make for a single track).</summary>
    public static void VerifyFade(IReadOnlyList<double> durations, double fade)
    {
        if (fade <= 0 || durations.Count < 2)
        {
            return;
        }

        var shortest = durations.Min();
        if (fade > shortest / 2 + Tolerance)
        {
            throw new MusicException(400, $"The fade ({fade:0.###} s) is longer than half of the shortest track ({shortest:0.###} s).");
        }
    }

    public static IReadOnlyList<double> Starts(IReadOnlyList<double> durations, double fade)
    {
        var starts = new List<double>(durations.Count);
        double elapsed = 0;
        for (var i = 0; i < durations.Count; i++)
        {
            var start = Math.Max(0, elapsed - (i > 0 ? fade : 0));
            starts.Add(start);
            elapsed = start + durations[i];
        }

        return starts;
    }

    /// <summary>Length of the assembled audio.</summary>
    public static double TotalSeconds(IReadOnlyList<double> durations, double fade) =>
        durations.Count == 0 ? 0 : Starts(durations, fade)[^1] + durations[^1];

    /// <summary>
    /// A YouTube chapter time: <c>MM:SS</c> under an hour, <c>H:MM:SS</c> above. Seconds are cut so the link lands at or before the
    /// start of the track; a start within 10 ms of the next second counts as that second (resampling leaves such errors).
    /// </summary>
    public static string Timestamp(double seconds)
    {
        var total = (int)(Math.Max(0, seconds) + 0.01);
        var (hours, rest) = Math.DivRem(total, 3600);
        var (minutes, secs) = Math.DivRem(rest, 60);
        return hours > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{hours}:{minutes:00}:{secs:00}")
            : string.Create(CultureInfo.InvariantCulture, $"{minutes:00}:{secs:00}");
    }

    /// <summary>One <c>timestamp title</c> line per chapter, to paste in a YouTube description.</summary>
    public static string Text(IEnumerable<Chapter> chapters) =>
        string.Join('\n', chapters.Select(c => $"{Timestamp(c.StartSeconds)} {c.Title}"));

    /// <summary>A title on one line (a chapter is one line of the description).</summary>
    public static string OneLine(string title) => string.Join(' ', title.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
}
