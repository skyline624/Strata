using System.Text.Json;
using ServeurIa.Core.Tasks;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

public sealed record CreatePlaylistBody(string? Name, string? Source = null, string? Format = null, double? FadeSeconds = null);

/// <summary>Null leaves a field as it is. The background, the retained takes and the track order have their own routes.</summary>
public sealed record PatchPlaylistBody(
    string? Name = null,
    string? Source = null,
    string? Format = null,
    double? FadeSeconds = null,
    string? ChaptersText = null,
    string? VideoTitle = null,
    string? Description = null,
    string? ScenePrompt = null,
    string? MotionPrompt = null,
    string? LoopMode = null,
    double? LoopFadeSeconds = null,
    string? ThumbnailTitle = null,
    string? ThumbnailSubtitle = null,
    string? ThumbnailColor = null,
    string? ThumbnailPosition = null);

public sealed record CreateTrackBody(string? Title, string? OriginalTitle = null, string? Artist = null, string? Notes = null);

public sealed record PatchTrackBody(string? Title = null, string? OriginalTitle = null, string? Artist = null, string? Notes = null);

public sealed record MediaIdBody(Guid? MediaId);

public sealed record AddTakesBody(List<Guid>? MediaIds);

public sealed record MoveTakeBody(Guid MediaId, Guid ToTrackId);

public sealed record MergeTracksBody(Guid IntoTrackId, List<Guid>? TrackIds);

public sealed record OrderBody(List<Guid>? TrackIds);

public sealed record ImportFolderBody(string? Path);

public sealed record AssembleBody(string? Format = null, double? FadeSeconds = null);

public sealed record VideoBody(string? LoopMode = null, double? LoopFadeSeconds = null);

public sealed record ThumbnailBody(string? Title = null, string? Subtitle = null, string? Color = null, string? Position = null, Guid? ImageMediaId = null);

/// <summary><see cref="Parts"/>: any of <c>trackTitles</c>, <c>videoTitles</c>, <c>scene</c>, <c>description</c> (all four when omitted).</summary>
public sealed record DraftBody(List<string>? Parts = null, List<Guid>? TrackIds = null, string? Model = null);

public sealed record TrackDto(
    Guid Id,
    Guid PlaylistId,
    int Position,
    string Title,
    string OriginalTitle,
    string Artist,
    string Notes,
    IReadOnlyList<Guid> Takes,
    Guid? RetainedTakeMediaId,
    IReadOnlyList<string> TitleProposals);

public sealed record JobDto(string? State, Guid? TaskId, string? Error);

public sealed record AssemblyDto(string Format, double FadeSeconds, Guid? MediaId, JobDto Job);

public sealed record ThumbnailDto(string Title, string Subtitle, string Color, string Position, Guid? MediaId);

public sealed record PublicationDto(
    string VideoTitle,
    IReadOnlyList<string> VideoTitleProposals,
    string Description,
    string ScenePrompt,
    string MotionPrompt,
    Guid? BackgroundMediaId,
    string LoopMode,
    double LoopFadeSeconds,
    ThumbnailDto Thumbnail,
    Guid? VideoMediaId,
    JobDto Video,
    JobDto Draft);

/// <summary><see cref="Tracks"/> is null in lists and set on a single playlist.</summary>
public sealed record PlaylistDto(
    Guid Id,
    string Name,
    string Source,
    string State,
    int TrackCount,
    int RetainedCount,
    AssemblyDto Assembly,
    string ChaptersText,
    PublicationDto Publication,
    DateTimeOffset CreatedAt,
    DateTimeOffset UpdatedAt,
    IReadOnlyList<TrackDto>? Tracks);

public sealed record ImportedFileDto(string FileName, Guid MediaId, Guid TrackId, bool NewTrack);

public sealed record SkippedFileDto(string FileName, string Reason);

public sealed record ImportResultDto(IReadOnlyList<ImportedFileDto> Imported, IReadOnlyList<SkippedFileDto> Skipped, IReadOnlyList<TrackDto> Tracks);

public static class Views
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static TrackDto ToDto(PlaylistTrack t) => new(t.Id, t.PlaylistId, t.Position, t.Title, t.OriginalTitle, t.Artist, t.Notes, t.Takes, t.RetainedTakeMediaId, t.TitleProposals);

    /// <summary>"running" while a job runs, else how far the playlist went: draft, assembled (audio made), rendered (video made).</summary>
    public static string StateOf(Playlist p) =>
        Running(p.AssemblyState) || Running(p.VideoState) || Running(p.DraftState) ? "running"
        : p.VideoMediaId is not null ? "rendered"
        : p.AssemblyMediaId is not null ? "assembled"
        : "draft";

    public static bool Running(JobState? state) => state is JobState.Queued or JobState.Running;

    private static JobDto Job(JobState? state, Guid? taskId, string? error) => new(state?.ToString(), taskId, error);

    public static PlaylistDto ToDto(Playlist p, IReadOnlyList<PlaylistTrack> tracks, bool withTracks) => new(
        p.Id,
        p.Name,
        p.Source,
        StateOf(p),
        tracks.Count,
        tracks.Count(t => t.RetainedTakeMediaId is not null),
        new AssemblyDto(p.AssemblyFormat, p.FadeSeconds, p.AssemblyMediaId, Job(p.AssemblyState, p.AssemblyTaskId, p.AssemblyError)),
        p.ChaptersText,
        new PublicationDto(
            p.VideoTitle,
            p.VideoTitleProposals,
            p.Description,
            p.ScenePrompt,
            p.MotionPrompt,
            p.BackgroundMediaId,
            p.LoopMode,
            p.LoopFadeSeconds,
            new ThumbnailDto(p.ThumbnailTitle, p.ThumbnailSubtitle, p.ThumbnailColor, p.ThumbnailPosition, p.ThumbnailMediaId),
            p.VideoMediaId,
            Job(p.VideoState, p.VideoTaskId, p.VideoError),
            Job(p.DraftState, p.DraftTaskId, p.DraftError)),
        p.CreatedAt,
        p.UpdatedAt,
        withTracks ? [.. tracks.OrderBy(t => t.Position).Select(ToDto)] : null);
}
