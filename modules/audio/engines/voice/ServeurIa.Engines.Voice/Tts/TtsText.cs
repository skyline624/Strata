using System.Text;
using System.Text.RegularExpressions;

namespace ServeurIa.Engines.Voice.Tts;

/// <summary>Text preparation shared by the synthesis engines: strip emoji and markdown, then split into sentences.</summary>
public static partial class TtsText
{
    /// <summary>A sentence without end punctuation longer than this is cut (at a comma when possible).</summary>
    public const int DefaultMaxChars = 200;

    /// <summary>Cleans <paramref name="text"/> and splits it into sentence-sized pieces for streamed synthesis.</summary>
    public static IReadOnlyList<string> Prepare(string text) => [.. SplitSentences(Clean(text))];

    /// <summary>Splits on . ! ? … and cuts long unpunctuated runs at the last comma of each window.</summary>
    public static IEnumerable<string> SplitSentences(string text, int maxChars = DefaultMaxChars)
    {
        var current = new StringBuilder();
        foreach (var rune in text.EnumerateRunes())
        {
            current.Append(rune.ToString());
            if (rune.Value is '.' or '!' or '?' or '…')
            {
                foreach (var piece in Chunk(current.ToString(), maxChars))
                {
                    yield return piece;
                }

                current.Clear();
            }
        }

        foreach (var piece in Chunk(current.ToString(), maxChars))
        {
            yield return piece;
        }
    }

    /// <summary>Removes emoji and markdown markup (LLM answers are full of both), and turns line breaks into sentence boundaries.</summary>
    public static string Clean(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return "";
        }

        text = RemoveEmoji(text);
        text = CodeFence().Replace(text, "");
        text = InlineCode().Replace(text, "$1");
        text = Image().Replace(text, "$1");
        text = Link().Replace(text, "$1");
        text = Heading().Replace(text, "");
        text = Quote().Replace(text, "");
        text = Rule().Replace(text, "");
        text = Bullet().Replace(text, "");
        text = Bold().Replace(text, "$1");
        text = BoldUnderscore().Replace(text, "$1");
        text = Strike().Replace(text, "$1");
        text = Italic().Replace(text, "$1");
        text = ItalicUnderscore().Replace(text, "$1");
        text = TableSeparator().Replace(text, "");
        text = TableEdges().Replace(text, "$1");
        text = TableCell().Replace(text, ", ");

        var joined = new StringBuilder();
        foreach (var raw in text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n'))
        {
            var line = raw.Trim();
            if (line.Length == 0)
            {
                continue;
            }

            if (joined.Length > 0)
            {
                joined.Append(".!?…:;".Contains(joined[^1]) ? " " : ". ");
            }

            joined.Append(line);
        }

        text = Spaces().Replace(joined.ToString(), " ");
        text = SpaceBeforePunctuation().Replace(text, "$1");
        text = RepeatedMarks().Replace(text, "$1");
        text = RepeatedDots().Replace(text, ".");
        return text.Trim();
    }

    public static string RemoveEmoji(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var rune in text.EnumerateRunes())
        {
            var cp = rune.Value;
            var pictograph = cp >= 0x10000
                || cp is >= 0x2190 and <= 0x21FF or >= 0x2300 and <= 0x23FF or >= 0x25A0 and <= 0x25FF
                    or >= 0x2600 and <= 0x27BF or >= 0x2B00 and <= 0x2BFF or >= 0xFE00 and <= 0xFE0F
                || cp is 0x200D or 0x20E3 or 0x2122 or 0x2139;
            if (!pictograph)
            {
                sb.Append(rune.ToString());
            }
        }

        return sb.ToString();
    }

    private static IEnumerable<string> Chunk(string raw, int max)
    {
        var s = raw.Trim();
        if (s.Length == 0)
        {
            yield break;
        }

        if (s.Length <= max)
        {
            yield return s;
            yield break;
        }

        var position = 0;
        while (position < s.Length)
        {
            var take = Math.Min(max, s.Length - position);
            var comma = s.LastIndexOf(',', position + take - 1, take);
            if (comma > position + 20)
            {
                take = comma - position + 1;
            }

            yield return s.Substring(position, take).Trim();
            position += take;
        }
    }

    [GeneratedRegex("```[^\n]*")]
    private static partial Regex CodeFence();

    [GeneratedRegex("`([^`]*)`")]
    private static partial Regex InlineCode();

    [GeneratedRegex(@"!\[([^\]]*)\]\([^)]*\)")]
    private static partial Regex Image();

    [GeneratedRegex(@"\[([^\]]*)\]\([^)]*\)")]
    private static partial Regex Link();

    [GeneratedRegex(@"(?m)^[ \t]{0,3}#{1,6}[ \t]*")]
    private static partial Regex Heading();

    [GeneratedRegex(@"(?m)^[ \t]{0,3}>+[ \t]?")]
    private static partial Regex Quote();

    [GeneratedRegex(@"(?m)^[ \t]{0,3}([-*_])([ \t]*\1){2,}[ \t]*$")]
    private static partial Regex Rule();

    [GeneratedRegex(@"(?m)^[ \t]{0,3}[-*+][ \t]+")]
    private static partial Regex Bullet();

    [GeneratedRegex(@"\*\*([^*]+)\*\*")]
    private static partial Regex Bold();

    [GeneratedRegex("__([^_]+)__")]
    private static partial Regex BoldUnderscore();

    [GeneratedRegex("~~([^~]+)~~")]
    private static partial Regex Strike();

    [GeneratedRegex(@"\*([^*\n]+)\*")]
    private static partial Regex Italic();

    [GeneratedRegex(@"(?<![A-Za-z0-9])_([^_\n]+)_(?![A-Za-z0-9])")]
    private static partial Regex ItalicUnderscore();

    [GeneratedRegex(@"(?m)^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$")]
    private static partial Regex TableSeparator();

    [GeneratedRegex(@"(?m)^[ \t]*\|(.+)\|[ \t]*$")]
    private static partial Regex TableEdges();

    [GeneratedRegex(@"[ \t]*\|[ \t]*")]
    private static partial Regex TableCell();

    [GeneratedRegex(@"[ \t]+")]
    private static partial Regex Spaces();

    [GeneratedRegex(@"\s+([.,!?…;:])")]
    private static partial Regex SpaceBeforePunctuation();

    [GeneratedRegex(@"([!?])\1+")]
    private static partial Regex RepeatedMarks();

    [GeneratedRegex(@"\.{2,}")]
    private static partial Regex RepeatedDots();
}
