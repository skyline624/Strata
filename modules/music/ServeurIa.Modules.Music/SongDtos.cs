using System.Text.Json;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>
/// What a caller asks for a song. Lyrics and style are required; the rest is optional. <see cref="ChainOfThought"/> is
/// <c>full</c> (default), <c>melody</c> or <c>off</c>; <see cref="AbcScore"/> is a score to follow (the model writes its own when omitted).
/// </summary>
public sealed record SongBody(
    string? Model = null,
    string? Lyrics = null,
    string? Style = null,
    string? AbcScore = null,
    string? ChainOfThought = null,
    int? Steps = null,
    float? Cfg = null,
    long? Seed = null);

/// <summary>A variation: the parameters of the source song with a new seed (random unless given). <see cref="KeepScore"/> false lets the model write a new score.</summary>
public sealed record VaryBody(long? Seed = null, bool? KeepScore = null);

/// <summary>The ABC score only (no audio). Lyrics are optional here.</summary>
public sealed record ScoreBody(string? Model = null, string? Lyrics = null, string? Style = null, string? ChainOfThought = null, long? Seed = null);

/// <summary>Puts the audio of a finished song in a playlist as a new track. <see cref="Title"/> defaults to the first line of the lyrics.</summary>
public sealed record FromSongBody(Guid SongId, string? Title = null);

public sealed record SongDto(
    Guid Id,
    string EngineId,
    string ModelId,
    string Lyrics,
    string Style,
    string? AbcScore,
    string ChainOfThought,
    int Steps,
    double? Cfg,
    long? Seed,
    string State,
    Guid TaskId,
    Guid? MediaId,
    double? DurationSeconds,
    IReadOnlyList<string> Warnings,
    Guid? ParentSongId,
    DateTimeOffset CreatedAt,
    DateTimeOffset? EndedAt,
    string? Error);

/// <summary>The answer of <c>POST /api/music/scores</c>: the score arrives in the result of the task.</summary>
public sealed record ScoreStartedDto(Guid TaskId, string State);

public static class SongViews
{
    public static SongDto ToDto(Song s) => new(
        s.Id,
        s.EngineId,
        s.ModelId,
        s.Lyrics,
        s.Style,
        s.AbcScore,
        s.ChainOfThought,
        s.Steps,
        s.Cfg,
        s.Seed,
        s.State.ToString(),
        s.TaskId,
        s.MediaId,
        s.DurationSeconds,
        JsonSerializer.Deserialize<List<string>>(s.WarningsJson) ?? [],
        s.ParentSongId,
        s.CreatedAt,
        s.EndedAt,
        s.Error);
}
