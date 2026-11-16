using System.Text.RegularExpressions;

namespace ServeurIa.Modules.Video;

/// <summary>A business error of the prompt composer (<see cref="Code"/> is stable, <see cref="Details"/> says where).</summary>
public sealed class Ref2VaException(string code, string message, IReadOnlyDictionary<string, object?>? details = null) : Exception(message)
{
    public string Code { get; } = code;

    public IReadOnlyDictionary<string, object?> Details { get; } = details ?? new Dictionary<string, object?>();
}

/// <summary>
/// A reference given to H3 (a video or an image) with its role. Texts are in English, without a final period.
/// <see cref="Description"/>: a lowercase noun phrase ("a moody neon still"); for the structure, a clause added to its definition.
/// <see cref="Provides"/> (structure): what the video brings ("the static camera and its framing").
/// <see cref="Keeps"/>: for the structure, a plural noun phrase the template follows with "follow &lt;Video N&gt;"; for the others, a full clause.
/// <see cref="Preservation"/>: <c>fully_preserved</c>, <c>partially_preserved</c> or <c>weak_reference</c>; by default the one of the role.
/// </summary>
public sealed record Ref2VaReference(string? Path, bool Video, string? Role, string? Description = null, string? Provides = null, string? Keeps = null, string? Preservation = null);

/// <summary>A character made by its LoRA and the text. <see cref="Action"/> is full sentences; with several characters, they must name the character.</summary>
public sealed record Ref2VaCharacter(
    string? Name,
    string? Description,
    string? Anatomy,
    string? Action,
    string? Gestures = null,
    string? Placement = null,
    string? Support = null,
    IReadOnlyList<string>? Constants = null);

/// <summary>A piece of the set in weak_reference. <see cref="Invented"/> is a plural noun phrase; <see cref="Organic"/> false drops the "irregular and organic" clause.</summary>
public sealed record Ref2VaElement(string? Description, string? Retained, string? Invented = null, bool Organic = true);

public sealed record Ref2VaRequest(
    string? Framing,
    string? Style,
    string? Summary,
    IReadOnlyList<Ref2VaCharacter>? Characters = null,
    IReadOnlyList<Ref2VaReference>? References = null,
    IReadOnlyList<Ref2VaElement>? Elements = null,
    IReadOnlyList<string>? Details = null,
    string? Sound = null,
    string? Music = null,
    IReadOnlyList<string>? Constraints = null,
    bool FixedCamera = true,
    bool Continuation = false);

public sealed record Ref2VaLabels(IReadOnlyList<string> References, IReadOnlyDictionary<string, string> Characters, IReadOnlyList<string> Elements);

public sealed record Ref2VaResult(string Prompt, Ref2VaLabels Labels);

/// <summary>
/// Deterministic composer of the official MiniMax H3 ref2va prompt, in two layers: structure (the grey previz video gives camera,
/// framing and layout only) and content (characters created by their LoRA, set elements, one shot, sound and music).
/// A port of <c>sequences/redaction/ref2va.py</c> (<c>verifier</c>, <c>etiqueter</c>, <c>rediger</c>); the warnings of <c>avertir</c> are not ported.
/// </summary>
public static partial class Ref2Va
{
    public const string DefaultGestures = "like a real, living character, with weight and physical contact";

    private const string GreyNeverKept = "its grey clay surfaces and simple geometric shapes are never kept";
    private const string NothingGrey = "nothing looks like grey clay, boxes or flat geometric panels";
    private const string GenerationType = "[reference generation]";
    private const string ContinuationType = "[video continuation + reference generation]";
    private const string SeamlessContinuation = "The shot continues seamlessly from the previous moment, without any cut.";

    private static readonly string[] Roles = ["structure", "decor", "style", "character"];
    private static readonly string[] Preservations = ["fully_preserved", "partially_preserved", "weak_reference"];

    private static readonly char[] EndMarks = ".;:,!? ".ToCharArray();
    private static readonly char[] SoftMarks = ";:, ".ToCharArray();

    // A sentence already ended, possibly followed by a closing quote or bracket.
    [GeneratedRegex("[.!?][\"'”’)\\]]*$")]
    private static partial Regex Ended();

    // ";:," glued to the end of a sentence: "waits;." becomes "waits.".
    [GeneratedRegex("\\s*[;:,]+\\s*(?=[.!?]+[\"'”’)\\]]*$)")]
    private static partial Regex PunctuationBeforeEnd();

    public static Ref2VaResult Compose(Ref2VaRequest request)
    {
        Verify(request);
        var references = request.References ?? [];
        var characters = request.Characters ?? [];
        var elements = request.Elements ?? [];
        var (referenceLabels, characterLabels, elementLabels) = Label(request);

        var structure = references.Select((r, i) => (Reference: r, Label: referenceLabels[i])).FirstOrDefault(x => x.Reference.Role == "structure").Label;
        var definitions = new List<string>();
        var retention = new List<string>();
        for (var i = 0; i < references.Count; i++)
        {
            var (reference, label) = (references[i], referenceLabels[i]);
            var preservation = reference.Preservation ?? (reference.Role == "structure" ? "partially_preserved" : "weak_reference");
            if (reference.Role == "structure")
            {
                var text = $"{label} is a grey clay previz render of the target shot without any character: untextured grey proxy shapes with no color, no materials and no real lighting";
                if (Net(reference.Description) is { Length: > 0 } description)
                {
                    text += $"; {description}";
                }

                definitions.Add($"{text}. It provides the STRUCTURE of the shot only: {Net(reference.Provides)}.");
                retention.Add($"{label} ({Net(reference.Provides)}): {preservation} - {Net(reference.Keeps)} follow {label}; {GreyNeverKept}.");
            }
            else
            {
                definitions.Add($"{label} is {Net(reference.Description)}.");
                var keeps = Net(reference.Keeps) is { Length: > 0 } k ? k : "only its general look is retained";
                retention.Add($"{label}: {preservation} - {keeps}.");
            }
        }

        for (var i = 0; i < characters.Count; i++)
        {
            var (character, label) = (characters[i], characterLabels[i]);
            var created = structure is not null ? $"It is not in {structure}: it is entirely created" : "It is entirely created";
            definitions.Add($"{label} is {character.Name}, {Net(character.Description)}: {Net(character.Anatomy)}. {created} from the {character.Name} identity and moves like a real, living character.");
            var origin = structure is not null ? $"not present in {structure}; its look" : "its look";
            var sources = $"the {character.Name} identity{(request.Continuation ? ", the previous moment" : "")}";
            retention.Add($"{label} (appears in [Shot 1]): weak_reference - {origin}, its body and all its movements come only from {sources} and the description below.");
        }

        for (var i = 0; i < elements.Count; i++)
        {
            var (element, label) = (elements[i], elementLabels[i]);
            definitions.Add($"{label} is {Net(element.Description)}.");
            var text = $"{label} (appears in [Shot 1]): weak_reference - {Net(element.Retained)}";
            if (element.Organic)
            {
                var invented = Net(element.Invented) is { Length: > 0 } inv ? $"{inv} are" : "everything else is";
                text += $"; {invented} entirely invented, irregular and organic, never boxy";
            }

            retention.Add(text + ".");
        }

        var plan = new List<string> { Sentence(request.Framing) };
        if (request.Continuation)
        {
            plan.Insert(0, SeamlessContinuation);
        }

        var several = characters.Count > 1;
        for (var i = 0; i < characters.Count; i++)
        {
            var (character, label) = (characters[i], characterLabels[i]);
            // With several characters "It" would be ambiguous: the name replaces it.
            var subject = several ? character.Name : "It";
            var gestures = Net(character.Gestures) is { Length: > 0 } g ? g : DefaultGestures;
            if (Net(character.Placement) is { Length: > 0 } placement)
            {
                plan.Add($"{character.Name} ({label}) {placement}.");
                plan.Add($"{subject} behaves and moves {gestures}.");
            }
            else
            {
                plan.Add($"{character.Name} ({label}) behaves and moves {gestures}.");
            }

            plan.Add(Sentence(character.Action));
            var on = Net(character.Support) is { Length: > 0 } support ? $" across {support}" : "";
            plan.Add($"{subject} never slides{on}: every change of place or direction comes from its own steps, and every change of view is a real rotation of its whole body, never a morph between views.");
        }

        plan.AddRange((request.Details ?? []).Where(d => Net(d).Length > 0).Select(Sentence));
        var constraints = new List<string> { $"one single continuous shot with no cuts{(request.FixedCamera ? " and no camera movement" : "")}" };
        foreach (var character in characters)
        {
            constraints.AddRange((character.Constants ?? []).Select(Net).Where(c => c.Length > 0).Select(c => $"{character.Name} {c}"));
        }

        constraints.Add(NothingGrey);
        constraints.AddRange((request.Constraints ?? []).Select(Net).Where(c => c.Length > 0));
        constraints.Add("no readable text");
        plan.Add($"CONSTRAINTS: {string.Join("; ", constraints)}.");

        var sections = new List<string>
        {
            "subject_definitions:\n" + string.Join('\n', definitions),
            $"summary:\n{(request.Continuation ? ContinuationType : GenerationType)} {Sentence(request.Summary)}",
            "retention_analysis:\n" + string.Join('\n', retention),
            $"detailed_description:\nThe target video is {Net(request.Style)}.\n[Shot 1] " + string.Join(' ', plan),
        };
        if (Net(request.Sound).Length > 0)
        {
            sections.Add($"overall_soundscape:\n{Sentence(request.Sound)}");
        }

        if (Net(request.Music).Length > 0)
        {
            sections.Add($"non_diegetic_music:\n{Sentence(request.Music)}");
        }

        return new Ref2VaResult(
            string.Join("\n\n", sections),
            new Ref2VaLabels(referenceLabels, characters.Select((c, i) => (c.Name!, characterLabels[i])).ToDictionary(x => x.Item1, x => x.Item2), elementLabels));
    }

    /// <summary>References in order (videos and images counted apart), then characters and set elements share the Subject numbers.</summary>
    public static (List<string> References, List<string> Characters, List<string> Elements) Label(Ref2VaRequest request)
    {
        List<string> references = [];
        int videos = 0, images = 0;
        foreach (var reference in request.References ?? [])
        {
            references.Add(reference.Video ? $"<Video {++videos}>" : $"<Image {++images}>");
        }

        var characters = (request.Characters ?? []).Count;
        var subjects = Enumerable.Range(1, characters + (request.Elements ?? []).Count).Select(n => $"<Subject {n}>").ToList();
        return (references, subjects[..characters], subjects[characters..]);
    }

    private static void Verify(Ref2VaRequest request)
    {
        Require(new() { ["framing"] = request.Framing, ["style"] = request.Style, ["summary"] = request.Summary }, "request");
        var structures = new List<string>();
        var references = request.References ?? [];
        for (var i = 0; i < references.Count; i++)
        {
            var (reference, where) = (references[i], $"references[{i}]");
            if (reference.Role is null || !Roles.Contains(reference.Role))
            {
                throw new Ref2VaException("unknown_role", "Unknown reference role.", new Dictionary<string, object?> { ["where"] = where, ["roles"] = Roles.Where(r => r != "character").ToArray() });
            }

            if (reference.Role == "character")
            {
                throw new Ref2VaException("unsupported_role", "A character reference is not supported: describe the character by the card of its LoRA.", new Dictionary<string, object?> { ["where"] = where });
            }

            if (reference.Preservation is not null && !Preservations.Contains(reference.Preservation))
            {
                throw new Ref2VaException("unknown_preservation", "Unknown preservation level.", new Dictionary<string, object?> { ["where"] = where, ["preservations"] = Preservations });
            }

            if (reference.Role == "structure")
            {
                if (!reference.Video)
                {
                    throw new Ref2VaException("structure_not_video", "The structure reference must be a video (the rendered previz).", new Dictionary<string, object?> { ["where"] = where, ["path"] = reference.Path });
                }

                Require(new() { ["provides"] = reference.Provides, ["keeps"] = reference.Keeps }, where);
                structures.Add(where);
            }
            else
            {
                Require(new() { ["description"] = reference.Description }, where);
            }
        }

        if (structures.Count > 1)
        {
            throw new Ref2VaException("multiple_structures", "Only one structure reference is possible: the rendered previz.", new Dictionary<string, object?> { ["where"] = structures });
        }

        var characters = request.Characters ?? [];
        for (var i = 0; i < characters.Count; i++)
        {
            var c = characters[i];
            Require(new() { ["name"] = c.Name, ["description"] = c.Description, ["anatomy"] = c.Anatomy, ["action"] = c.Action }, $"characters[{i}]");
        }

        var names = characters.Select(c => string.Join(' ', c.Name!.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).ToLowerInvariant()).ToList();
        var duplicates = names.Where(n => names.Count(x => x == n) > 1).Distinct().Order(StringComparer.Ordinal).ToList();
        if (duplicates.Count > 0)
        {
            throw new Ref2VaException("duplicate_character", "Two characters have the same name: each one needs its own (its LoRA).", new Dictionary<string, object?> { ["names"] = duplicates });
        }

        var elements = request.Elements ?? [];
        for (var i = 0; i < elements.Count; i++)
        {
            Require(new() { ["description"] = elements[i].Description, ["retained"] = elements[i].Retained }, $"elements[{i}]");
        }
    }

    private static void Require(Dictionary<string, string?> values, string where)
    {
        var missing = values.Where(v => Net(v.Value).Length == 0).Select(v => v.Key).ToList();
        if (missing.Count > 0)
        {
            throw new Ref2VaException("field_required", "Fields the prompt needs are empty.", new Dictionary<string, object?> { ["where"] = where, ["fields"] = missing });
        }
    }

    /// <summary>Whitespace normalised, no final <c>.;:,!?</c> (the template punctuates).</summary>
    private static string Net(string? text) =>
        string.Join(' ', (text ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).TrimEnd(EndMarks);

    /// <summary>A sentence with one end mark: trailing <c>;:,</c> removed (even before a period), <c>.!?</c> kept, else a period added.</summary>
    private static string Sentence(string? text)
    {
        var clean = string.Join(' ', (text ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)).TrimEnd(SoftMarks);
        clean = PunctuationBeforeEnd().Replace(clean, "");
        return clean.Length == 0 || Ended().IsMatch(clean) ? clean : clean + ".";
    }
}
