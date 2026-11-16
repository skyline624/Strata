using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace ServeurIa.Modules.Music;

/// <summary>
/// What a file name says about its track. Port of the old playlist import (<c>rangEtTitre</c>): <c>01 - Title.mp3</c> is rank 1,
/// title "Title"; a file without a leading number has no rank and comes last. A trailing <c>(2)</c> (what browsers and Suno add to
/// a second download) is not part of the title: files that differ only by it are takes of the same track.
/// </summary>
public static partial class TrackNames
{
    public sealed record Parsed(int? Rank, string Title);

    public static Parsed Parse(string fileName)
    {
        var name = Path.GetFileNameWithoutExtension(fileName).Trim();
        int? rank = null;
        var title = name;
        var ranked = Ranked().Match(name);
        if (ranked.Success && int.TryParse(ranked.Groups[1].Value, CultureInfo.InvariantCulture, out var number))
        {
            rank = number;
            title = ranked.Groups[2].Value.Trim() is { Length: > 0 } rest ? rest : name;
        }
        else if (RankOnly().Match(name) is { Success: true } only && int.TryParse(only.Groups[1].Value, CultureInfo.InvariantCulture, out var alone))
        {
            rank = alone;
        }

        var stripped = TakeSuffix().Replace(title, "").Trim();
        return new Parsed(rank, stripped.Length > 0 ? stripped : title);
    }

    /// <summary>A comparable form of a title: no accents, no case, punctuation reduced to one space.</summary>
    public static string Key(string title)
    {
        var plain = new string([.. title.Normalize(NormalizationForm.FormD).Where(c => CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)]);
        return NonWord().Replace(plain.ToLowerInvariant(), " ").Trim();
    }

    /// <summary>The text file of the source video (<c>... titre et description.txt</c>): its first line is the title, the rest the description.</summary>
    public static bool IsDescriptionFile(string fileName) =>
        string.Equals(Path.GetExtension(fileName), ".txt", StringComparison.OrdinalIgnoreCase)
        && Key(Path.GetFileNameWithoutExtension(fileName)).Contains("titre et description", StringComparison.Ordinal);

    [GeneratedRegex(@"^\s*(\d+)\s*(?:[-–—._)]\s*|\s+)(.*)$")]
    private static partial Regex Ranked();

    [GeneratedRegex(@"^\s*(\d+)\s*$")]
    private static partial Regex RankOnly();

    [GeneratedRegex(@"\s*\(\d+\)\s*$")]
    private static partial Regex TakeSuffix();

    [GeneratedRegex(@"[^\p{L}\p{N}]+")]
    private static partial Regex NonWord();
}
