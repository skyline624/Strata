#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using Microsoft.AspNetCore.Authorization;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Modules.Music;

namespace ServeurIa.Brain.Mcp;

public sealed record PlaylistSummary(
    Guid Id,
    string Name,
    [property: Description("draft, assembled (audio made), rendered (video made) or running.")] string State,
    int TrackCount,
    [property: Description("Tracks with a retained take: those are the tracks the assembly uses.")] int RetainedCount,
    [property: Description("Library id of the assembled audio.")] Guid? AssemblyMediaId,
    string? AssemblyUrl,
    Guid? VideoMediaId,
    string? VideoUrl,
    Guid? ThumbnailMediaId,
    string? ThumbnailUrl,
    [property: Description("One 'MM:SS title' line per track, once assembled.")] string ChaptersText,
    string VideoTitle,
    DateTimeOffset UpdatedAt);

public sealed record PlaylistList(IReadOnlyList<PlaylistSummary> Playlists);

/// <summary>Playlists of the Music module: list them, assemble the retained takes, draft titles, scene and description. Same services as <c>/api/music</c>.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Music)]
public sealed class MusicTools(PlaylistService playlists, AssemblyService assembly, DraftingService drafting, ICurrentAccount current)
{
    [McpServerTool(Name = "music_list_playlists", Title = "List playlists", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the playlists of the account, most recently changed first, with their state, the assembled audio, the video and the chapters.")]
    public Task<PlaylistList> ListPlaylists(
        [Description("How many to return, 1 to 100. Default 20.")] int limit = 20,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var (list, tracks) = await playlists.ListAsync(current.AccountId!.Value, Math.Clamp(limit, 1, 100), 0, ct);
            return new PlaylistList([.. list.Select(p => new PlaylistSummary(
                p.Id,
                p.Name,
                Views.StateOf(p),
                tracks[p.Id].Count(),
                tracks[p.Id].Count(t => t.RetainedTakeMediaId is not null),
                p.AssemblyMediaId,
                Url(p.AssemblyMediaId),
                p.VideoMediaId,
                Url(p.VideoMediaId),
                p.ThumbnailMediaId,
                Url(p.ThumbnailMediaId),
                p.ChaptersText,
                p.VideoTitle,
                p.UpdatedAt))]);
        });

    [McpServerTool(Name = "music_assemble_playlist", Title = "Assemble a playlist", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Join the retained take of every track of a playlist, in order, into one audio file (mp3 320 kb/s or wav) with a cross-fade, and write the YouTube chapters. At most 60 tracks. It runs on the CPU and returns at once; poll music_list_playlists until the state is assembled: the audio is at assemblyUrl and the chapters in chaptersText.")]
    public Task<StartedJob> AssemblePlaylist(
        [Description("Id of the playlist.")] Guid playlist_id,
        [Description("'mp3' (default) or 'wav'.")] string? format = null,
        [Description("Cross-fade between two tracks in seconds, 0 to 10 and at most half of the shortest track. Omit to keep the playlist setting.")] double? fade_seconds = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var playlist = await assembly.StartAsync(current.AccountId!.Value, playlist_id, new AssembleBody(format, fade_seconds), ct);
            return new StartedJob(playlist.Id, playlist.AssemblyTaskId!.Value, playlist.AssemblyState!.Value.ToString());
        });

    [McpServerTool(Name = "music_draft_publication", Title = "Draft the publication texts", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Have the local model draft the texts of the YouTube publication: five title proposals per track and for the video, the prompt of the background scene and of its movement, and the description. Titles are kept as proposals on the tracks and on the playlist, never applied; the scene and the description overwrite the playlist fields. It returns at once; poll the task until it has ended.")]
    public Task<StartedJob> DraftPublication(
        [Description("Id of the playlist.")] Guid playlist_id,
        [Description("What to draft: any of trackTitles, videoTitles, scene, description. Omit for all four.")] string[]? parts = null,
        [Description("LLM model id. Omit for the first available one.")] string? model = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var playlist = await drafting.StartAsync(current.AccountId!.Value, playlist_id, new DraftBody(parts?.ToList(), null, model), ct);
            return new StartedJob(playlist.Id, playlist.DraftTaskId!.Value, playlist.DraftState!.Value.ToString());
        });

    private static string? Url(Guid? media) => media is { } id ? $"/api/media/{id}" : null;
}
