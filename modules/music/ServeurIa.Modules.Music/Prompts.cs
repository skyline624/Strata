using System.Text.Json;
using System.Text.RegularExpressions;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

public sealed record DraftMessage(string Role, string Text);

/// <summary>
/// The prompts the model gets to name tracks and videos, write the scene of the background and the description, and the reading
/// of its JSON answers. Ported from the old product (<c>playlist.ts</c> of the management console); the JSON keys are English
/// now (<c>titles</c>, <c>motion</c>, <c>hook</c>, <c>perfectFor</c>) and the old French keys are still understood.
/// </summary>
public static class Prompts
{
    public const int TitleCount = 5;
    public const int TrackTitleMax = 60;
    public const int VideoTitleMax = 110;
    public const int SourceMax = 4000;

    /// <summary>Titles shown to the model as examples for the video: never taken as they are.</summary>
    public static readonly IReadOnlyList<string> VideoExamples =
    [
        "NEON HIGHWAY '86 | 2 Hour Synthwave & Retrowave Mix",
        "MIDNIGHT ARCADE | Dark Synthwave & Cyberpunk Mix for Late Night Drives",
    ];

    /// <summary>What the drafting knows about a playlist: its tracks and the length of each one (when a take is known).</summary>
    public sealed record Context(Playlist Playlist, IReadOnlyList<PlaylistTrack> Tracks, IReadOnlyDictionary<Guid, double> Durations)
    {
        public double TotalSeconds => Tracks.Sum(t => Durations.GetValueOrDefault(t.Id));
    }

    /// <summary>The title of the source video: the first line of the source that is not a link.</summary>
    public static string SourceTitle(Playlist p) =>
        p.Source.Split('\n').Select(l => l.Trim()).FirstOrDefault(l => l.Length > 0 && !l.StartsWith("http", StringComparison.OrdinalIgnoreCase)) ?? "";

    public static string VideoTitleOf(Playlist p) => p.VideoTitle.Trim().Length > 0 ? p.VideoTitle.Trim() : p.Name.Trim();

    // ---- titles ----

    /// <summary>A new title chosen for a track (not the original one).</summary>
    private static bool IsChosen(PlaylistTrack t) =>
        t.Title.Trim().Length > 0 && (t.OriginalTitle.Trim().Length == 0 || TrackNames.Key(t.Title) != TrackNames.Key(t.OriginalTitle));

    private static IEnumerable<string> Chosen(Context c, Guid? except = null) =>
        c.Tracks.Where(t => t.Id != except && IsChosen(t)).Select(t => t.Title.Trim());

    /// <summary>What a proposal for a track must not repeat: its original title and those of the playlist, the source title, the titles already chosen.</summary>
    public static IReadOnlyList<string> ForbiddenForTrack(Context c, PlaylistTrack t) =>
        Distinct([t.OriginalTitle, .. c.Tracks.Select(x => x.OriginalTitle), SourceTitle(c.Playlist), .. Chosen(c, t.Id)]);

    public static IReadOnlyList<string> ForbiddenForVideo(Context c) =>
        Distinct([SourceTitle(c.Playlist), .. c.Tracks.Select(x => x.OriginalTitle), .. VideoExamples]);

    public static IReadOnlyList<DraftMessage> TrackTitles(Context c, PlaylistTrack t)
    {
        var chosen = Chosen(c, t.Id).ToList();
        var forbidden = ForbiddenForTrack(c, t).Where(x => !chosen.Contains(x)).ToList();
        var duration = c.Durations.GetValueOrDefault(t.Id);
        List<string> user = [$"Track {t.Position + 1} of {c.Tracks.Count} to rename."];
        if (t.Notes.Trim().Length > 0)
        {
            user.Add($"Sound notes: {OneLine(t.Notes)}");
        }

        if (duration > 0)
        {
            user.Add($"Duration: {SpokenDuration(duration)}");
        }

        if (user.Count == 1)
        {
            user.Add("No description available: rely on the playlist only.");
        }

        return
        [
            new("system", string.Join('\n', new[]
            {
                "You name the tracks of a music playlist for a YouTube video.",
                $"Reply with JSON only, exactly {{\"titles\": [...]}} holding {TitleCount} distinct English titles of 1 to 4 words each, short, evocative and in the spirit of the track described by the user.",
                chosen.Count > 0 ? $"The new titles already chosen for the other tracks are {Quoted(chosen)}: keep a coherent style with them and never repeat one." : "",
                $"Forbidden: never use the original title of this track, the original titles of the playlist tracks or the title of the original video ({Quoted(forbidden)}), no variant of them, and no artist or band name.",
            }.Where(l => l.Length > 0))),
            new("user", string.Join('\n', user)),
        ];
    }

    public static IReadOnlyList<DraftMessage> VideoTitles(Context c)
    {
        var chosen = Chosen(c).ToList();
        var forbidden = ForbiddenForVideo(c).Where(x => !VideoExamples.Contains(x)).ToList();
        var total = c.TotalSeconds;
        var lines = new[]
        {
            $"Number of tracks: {c.Tracks.Count}",
            NotesLine(c),
            total > 0 ? $"Total duration: {SpokenDuration(total)}" : "",
            chosen.Count > 0 ? $"New track titles: {Quoted(chosen)}" : "",
        }.Where(l => l.Length > 0);
        return
        [
            new("system", string.Join('\n', new[]
            {
                "You write the title of a YouTube music mix video.",
                $"Reply with JSON only, exactly {{\"titles\": [...]}} holding {TitleCount} distinct English titles in the usual format of this kind of mix: a short evocative name in capitals, a pipe, then the length and the genres, for example {Quoted(VideoExamples)}. Never reuse these examples.",
                "Base the titles on the sound notes of the tracks, the total duration (say \"2 Hour\" or \"1 Hour\" when it is close) and the mood of the new track titles.",
                $"Forbidden: never use the title of the original video or the original track titles ({Quoted(forbidden)}), no variant of them, no artist or band name and no channel name.",
            })),
            new("user", string.Join('\n', lines)),
        ];
    }

    // ---- scene and description ----

    public static IReadOnlyList<DraftMessage> Scene(Context c)
    {
        var lines = new[] { $"Video title: {VideoTitleOf(c.Playlist)}", NotesLine(c), c.Tracks.Count > 0 ? $"Track titles: {Quoted(c.Tracks.Select(t => t.Title.Trim()))}" : "" }.Where(l => l.Length > 0);
        return
        [
            new("system", SceneSystem),
            new("user", string.Join('\n', lines)),
        ];
    }

    private static readonly string SceneSystem = string.Join(
        '\n',
        "You design the background of a YouTube retro music mix video (synthwave, retrowave and related genres).",
        "Reply with JSON only, exactly {\"image\": \"...\", \"motion\": \"...\"}.",
        "\"image\": an English prompt for an image generator, 40 to 80 words: one wide 16:9 retro scene (setting, time of day, light, color palette, atmosphere), drawn from the sound notes and the era of the mix and from the video title. Prefer an empty landscape, cityscape or interior, with calm areas where a title can be laid over.",
        "\"motion\": a short English prompt, 1 or 2 sentences and under 40 words, animating that exact image as a seamless loop: only slow cyclic motion (neon signs pulsing, clouds drifting, a road scrolling by, rain falling, stars twinkling, steam rising), the camera still or almost still.",
        "Forbidden in both prompts: any text, letters, numbers, logos or readable signs, any recognizable person or character, and any artist, band, brand or channel name.");

    public static IReadOnlyList<DraftMessage> Description(Context c)
    {
        var source = c.Playlist.Source.Trim();
        source = source.Length > SourceMax ? source[..SourceMax] : source;
        var sourceTitle = SourceTitle(c.Playlist);
        var total = c.TotalSeconds;
        var lines = new[]
        {
            $"Video title: {VideoTitleOf(c.Playlist)}",
            NotesLine(c),
            c.Tracks.Count > 0 ? $"Track titles: {Quoted(c.Tracks.Select(t => t.Title.Trim()))}" : "",
            total > 0 ? $"Total duration: {SpokenDuration(total)}" : "",
        }.Where(l => l.Length > 0);
        return
        [
            new("system", string.Join('\n', new[]
            {
                "You write the introduction of the description of a YouTube retro music mix video, in the spirit of synthwave mix descriptions.",
                "Reply with JSON only, exactly {\"hook\": \"...\", \"perfectFor\": \"...\"}.",
                "\"hook\": English, exactly two short paragraphs separated by a blank line, 60 to 110 words in all: the first sets the atmosphere (the place, the light, the feeling of the music), the second suggests the listening moments. No hashtags, no links, no emoji, no track list.",
                "\"perfectFor\": a comma-separated list of 4 to 6 short listening moments or activities, for example \"night drives, deep focus, late-night coding\", without the words \"Perfect for\".",
                "Forbidden: never copy, quote or paraphrase the text of the original video description given below, never write the name of the original channel, and never use an artist or band name.",
                source.Length > 0 ? $"Original video description (forbidden, not a model):\n\"\"\"\n{source}\n\"\"\"" : "",
                sourceTitle.Length > 0 ? $"Original video title (forbidden): {Quoted([sourceTitle])}" : "",
            }.Where(l => l.Length > 0))),
            new("user", string.Join('\n', lines)),
        ];
    }

    // ---- reading the answers ----

    /// <summary>The titles of an answer (<c>titles</c> or the old <c>titres</c>; strings or objects with a title), cleaned.</summary>
    public static IReadOnlyList<string> ReadTitles(JsonElement answer)
    {
        var raw = First(answer, "titles", "titres");
        return raw is { ValueKind: JsonValueKind.Array }
            ? [.. raw.Value.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.String ? e.GetString()! : Text(e, "title", "titre")).Select(CleanTitle).Where(t => t.Length > 0)]
            : [];
    }

    /// <summary>The proposals that can be used: not empty, not too long, not twice, not a forbidden title (equal, or for a forbidden title of several words, contained). At most <paramref name="max"/>.</summary>
    public static IReadOnlyList<string> FilterTitles(IEnumerable<string> titles, IEnumerable<string> forbidden, int maxLength, int max = TitleCount)
    {
        var banned = forbidden.Select(TrackNames.Key).Where(k => k.Length > 0).ToList();
        var seen = new HashSet<string>();
        var kept = new List<string>();
        foreach (var raw in titles)
        {
            var title = CleanTitle(raw);
            var key = TrackNames.Key(title);
            if (key.Length == 0 || title.Length > maxLength || seen.Contains(key))
            {
                continue;
            }

            if (banned.Any(b => key == b || (b.Contains(' ', StringComparison.Ordinal) && $" {key} ".Contains($" {b} ", StringComparison.Ordinal))))
            {
                continue;
            }

            seen.Add(key);
            kept.Add(title);
            if (kept.Count >= max)
            {
                break;
            }
        }

        return kept;
    }

    /// <summary>(image prompt, motion prompt) of a scene answer; the motion may be missing. Null when there is no image prompt.</summary>
    public static (string Image, string Motion)? ReadScene(JsonElement answer) =>
        Text(answer, "image", "image_prompt", "prompt_image", "scene", "prompt") is { Length: > 0 } image
            ? (image, Text(answer, "motion", "mouvement", "movement", "motion_prompt", "prompt_mouvement", "animation"))
            : null;

    /// <summary>(hook, listening moments) of a description answer; the hook is a text or a list of paragraphs. Null when there is no hook.</summary>
    public static (string Hook, string PerfectFor)? ReadHook(JsonElement answer)
    {
        var raw = First(answer, "hook", "accroche", "description", "intro");
        IEnumerable<string> paragraphs = raw switch
        {
            { ValueKind: JsonValueKind.Array } => raw.Value.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.String ? e.GetString()! : ""),
            { ValueKind: JsonValueKind.String } => Regex.Split(raw.Value.GetString()!, @"\r?\n\s*\r?\n"),
            _ => [],
        };
        var hook = string.Join("\n\n", paragraphs.Select(OneLine).Where(p => p.Length > 0));
        if (hook.Length == 0)
        {
            return null;
        }

        var perfect = First(answer, "perfectFor", "perfect_for", "pour");
        var list = perfect switch
        {
            { ValueKind: JsonValueKind.Array } => string.Join(", ", perfect.Value.EnumerateArray().Select(e => OneLine(e.ValueKind == JsonValueKind.String ? e.GetString()! : "")).Where(x => x.Length > 0)),
            { ValueKind: JsonValueKind.String } => OneLine(perfect.Value.GetString()!),
            _ => "",
        };
        list = Regex.Replace(list, @"^perfect for\s*:?\s*", "", RegexOptions.IgnoreCase).TrimEnd('.', ' ');
        return (hook, list);
    }

    /// <summary>The description text: video title, hook, "Playlist:" and the chapters, "Perfect for: ..."; an empty part is skipped.</summary>
    public static string AssembleDescription(string title, string? hook, string? chapters, string? perfectFor) =>
        string.Join("\n\n", new[]
        {
            title.Trim(),
            hook?.Trim() ?? "",
            chapters?.Trim() is { Length: > 0 } c ? $"\U0001F4FB Playlist:\n{c}" : "",
            perfectFor?.Trim() is { Length: > 0 } p ? $"Perfect for: {p}" : "",
        }.Where(part => part.Length > 0));

    // ---- helpers ----

    /// <summary>"2 h 05 (about 125 minutes)" under the form the model reads best.</summary>
    public static string SpokenDuration(double seconds)
    {
        var minutes = (int)Math.Floor(seconds / 60 + 0.5);
        return minutes >= 60 ? $"{minutes / 60} h {minutes % 60:00} (about {minutes} minutes)" : $"{minutes} minutes";
    }

    private static string NotesLine(Context c)
    {
        var notes = c.Tracks.Select(t => OneLine(t.Notes)).Where(n => n.Length > 0).Take(8).Select(n => n.Length > 400 ? n[..400] : n).ToList();
        return notes.Count > 0 ? $"Sound notes: {string.Join("; ", notes)}" : "";
    }

    private static string Quoted(IEnumerable<string> titles) => string.Join(", ", titles.Select(t => $"\"{t}\""));

    private static string OneLine(string text) => Chapters.OneLine(text);

    private static List<string> Distinct(IEnumerable<string> titles)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        return [.. titles.Select(t => t.Trim()).Where(t => t.Length > 0 && seen.Add(t))];
    }

    /// <summary>Without bullet or number in front, without quotes around, on one line.</summary>
    private static string CleanTitle(string title)
    {
        var text = Regex.Replace(title.Trim(), @"^(?:[-*•]|\d+[.)])\s+", "");
        return OneLine(text.Trim('"', '“', '”', '«', '»'));
    }

    private static JsonElement? First(JsonElement e, params string[] names)
    {
        foreach (var name in names)
        {
            if (e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var value))
            {
                return value;
            }
        }

        return null;
    }

    private static string Text(JsonElement e, params string[] names) =>
        First(e, names) is { ValueKind: JsonValueKind.String } v ? OneLine(v.GetString()!) : "";
}
