using System.Globalization;
using System.Text;

namespace ServeurIa.Modules.Audio.Pipeline;

/// <summary>Text renderings of turns. <see cref="Turn.Speaker"/> holds the name to print (person name or label).</summary>
public static class Formats
{
    public const string UnknownSpeaker = "UNKNOWN";

    public static readonly IReadOnlyList<string> Names = ["json", "text", "srt", "vtt", "dialogue"];

    public static string Timestamp(double seconds, char separator = ',')
    {
        var ms = (long)Math.Max(0, Math.Round(seconds * 1000, MidpointRounding.AwayFromZero));
        var time = TimeSpan.FromMilliseconds(ms);
        return string.Create(CultureInfo.InvariantCulture, $"{(long)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}{separator}{time.Milliseconds:000}");
    }

    public static string ShortTimestamp(double seconds)
    {
        var cs = (long)Math.Max(0, Math.Round(seconds * 100, MidpointRounding.AwayFromZero));
        var h = cs / 360_000;
        var m = cs % 360_000 / 6_000;
        var s = cs % 6_000 / 100;
        return string.Create(CultureInfo.InvariantCulture, $"{h:00}:{m:00}:{s:00}.{cs % 100:00}");
    }

    private static string Labelled(Turn turn) => turn.Speaker is null ? turn.Text : $"{turn.Speaker}: {turn.Text}";

    public static string ToPlainText(IEnumerable<Turn> turns) => string.Join(' ', turns.Select(t => t.Text).Where(t => t.Length > 0));

    public static string ToSrt(IEnumerable<Turn> turns)
    {
        var sb = new StringBuilder();
        var i = 1;
        foreach (var turn in turns)
        {
            if (i > 1)
            {
                sb.Append('\n');
            }

            sb.Append(CultureInfo.InvariantCulture, $"{i++}\n{Timestamp(turn.Start)} --> {Timestamp(turn.End)}\n{Labelled(turn)}\n");
        }

        return sb.ToString();
    }

    public static string ToVtt(IEnumerable<Turn> turns)
    {
        var sb = new StringBuilder("WEBVTT\n\n");
        var first = true;
        foreach (var turn in turns)
        {
            if (!first)
            {
                sb.Append('\n');
            }

            first = false;
            sb.Append(CultureInfo.InvariantCulture, $"{Timestamp(turn.Start, '.')} --> {Timestamp(turn.End, '.')}\n{Labelled(turn)}\n");
        }

        return sb.ToString();
    }

    public static string ToDialogue(IEnumerable<Turn> turns) =>
        string.Join('\n', turns.Select(t => $"[{ShortTimestamp(t.Start)}] {t.Speaker ?? UnknownSpeaker}: {t.Text}"));

    /// <summary>One line per turn with a coarse timestamp, the layout summary prompts expect.</summary>
    public static string ToPromptDialogue(IEnumerable<Turn> turns, string unknown) =>
        string.Join('\n', turns.Where(t => t.Text.Length > 0).Select(t =>
        {
            var time = TimeSpan.FromSeconds((long)t.Start);
            return $"[{(long)time.TotalHours:00}:{time.Minutes:00}:{time.Seconds:00}] {t.Speaker ?? unknown}: {t.Text}";
        }));
}
