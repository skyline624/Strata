using System.Text.Json;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public sealed record TranscriptionSummaryDto(
    Guid Id,
    string Title,
    TranscriptionStatus Status,
    Guid TaskId,
    string? Language,
    double? DurationSeconds,
    int SpeakerCount,
    DateTimeOffset CreatedAt,
    string? Error);

public sealed record SpeakerDto(string Label, Guid? PersonId, string? Name, double? Score, double SpeechSeconds, bool CanLearn);

public sealed record TurnDto(string? Speaker, double Start, double End, string Text);

public sealed record TranscriptionDto(
    Guid Id,
    string Title,
    TranscriptionStatus Status,
    Guid TaskId,
    string? Language,
    double? DurationSeconds,
    int SpeakerCount,
    DateTimeOffset CreatedAt,
    string? Error,
    IReadOnlyList<SpeakerDto> Speakers,
    IReadOnlyList<TurnDto> Turns,
    string MediaUrl);

public sealed record PrintDto(Guid Id, string ModelId, double SpeechSeconds, string Source, DateTimeOffset ConsentAt, DateTimeOffset CreatedAt);

public sealed record PersonDto(Guid Id, string Name, string[] Aliases, IReadOnlyList<PrintDto> Prints, DateTimeOffset CreatedAt);

public sealed record SummaryDto(Guid Id, Guid TranscriptionId, string Style, string? Model, string Language, string Text, DateTimeOffset CreatedAt);

public sealed record ReferenceVoiceDto(Guid Id, string Name, string Text, string Language, double DurationSeconds, DateTimeOffset ConsentAt, DateTimeOffset CreatedAt);

public sealed record BuiltinVoiceDto(string Id, string Language, string Model, bool Cloning);

/// <summary>What is kept in <see cref="Transcription.SpeakersJson"/>: the diarization embedding and the person bound to the speaker.</summary>
public sealed record StoredSpeaker(string Label, Guid? PersonId, double? Score, double SpeechSeconds, string? ModelId, float[]? Vector);

public static class Stored
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static List<Turn> Turns(Transcription t) => JsonSerializer.Deserialize<List<Turn>>(t.TurnsJson, Json) ?? [];

    public static List<StoredSpeaker> Speakers(Transcription t) => JsonSerializer.Deserialize<List<StoredSpeaker>>(t.SpeakersJson, Json) ?? [];

    public static void Set(Transcription t, IReadOnlyList<Turn> turns, IReadOnlyList<StoredSpeaker> speakers)
    {
        t.TurnsJson = JsonSerializer.Serialize(turns, Json);
        t.SpeakersJson = JsonSerializer.Serialize(speakers, Json);
    }

    public static void SetSpeakers(Transcription t, IReadOnlyList<StoredSpeaker> speakers) =>
        t.SpeakersJson = JsonSerializer.Serialize(speakers, Json);
}
