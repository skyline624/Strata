using Microsoft.EntityFrameworkCore;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public static class Views
{
    public static async Task<Dictionary<Guid, string>> PersonNamesAsync(IQueryable<Person> people, IEnumerable<Transcription> transcriptions, CancellationToken ct)
    {
        var ids = transcriptions.SelectMany(t => Stored.Speakers(t)).Where(s => s.PersonId is not null).Select(s => s.PersonId!.Value).Distinct().ToList();
        return ids.Count == 0 ? [] : await people.Where(p => ids.Contains(p.Id)).ToDictionaryAsync(p => p.Id, p => p.Name, ct);
    }

    public static TranscriptionSummaryDto ToSummary(Transcription t) =>
        new(t.Id, t.Title, t.Status, t.TaskId, t.Language, t.DurationSeconds, Stored.Speakers(t).Count, t.CreatedAt, t.Error);

    public static TranscriptionDto ToDto(Transcription t, IReadOnlyDictionary<Guid, string> names, AudioOptions options)
    {
        var speakers = Stored.Speakers(t);
        return new TranscriptionDto(
            t.Id,
            t.Title,
            t.Status,
            t.TaskId,
            t.Language,
            t.DurationSeconds,
            speakers.Count,
            t.CreatedAt,
            t.Error,
            [.. speakers.Select(s => new SpeakerDto(
                s.Label,
                s.PersonId,
                s.PersonId is { } id && names.TryGetValue(id, out var name) ? name : null,
                s.Score,
                s.SpeechSeconds,
                s.Vector is { Length: > 0 } && s.ModelId is not null && s.SpeechSeconds >= options.MinSpeechSeconds))],
            [.. Stored.Turns(t).Select(x => new TurnDto(x.Speaker, x.Start, x.End, x.Text))],
            $"/api/audio/transcriptions/{t.Id}/media");
    }

    /// <summary>Turns with the speaker label replaced by the person's name when there is one.</summary>
    public static List<Turn> DisplayTurns(Transcription t, IReadOnlyDictionary<Guid, string> names)
    {
        var byLabel = Stored.Speakers(t)
            .Where(s => s.PersonId is { } id && names.ContainsKey(id))
            .ToDictionary(s => s.Label, s => names[s.PersonId!.Value]);
        return [.. Stored.Turns(t).Select(x => x.Speaker is { } l && byLabel.TryGetValue(l, out var name) ? x with { Speaker = name } : x)];
    }

    public static SummaryDto ToDto(SummaryRecord s) => new(s.Id, s.TranscriptionId, s.Style, s.Model, s.Language, s.Text, s.CreatedAt);
}
