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

public sealed record SongSummary(
    Guid Id,
    string Model,
    [property: Description("Queued, Running, Succeeded, Failed or Cancelled.")] string State,
    string Style,
    string Lyrics,
    [property: Description("The ABC score used (given or written by the model), once known.")] string? AbcScore,
    long? Seed,
    [property: Description("Library id of the WAV, once the song is made.")] Guid? MediaId,
    [property: Description("Where the audio can be downloaded.")] string? MediaUrl,
    double? DurationSeconds,
    Guid? ParentSongId,
    string? Error,
    DateTimeOffset CreatedAt);

public sealed record SongList(IReadOnlyList<SongSummary> Songs);

/// <summary>Playlists and songs of the Music module: list playlists, assemble the retained takes, draft titles, scene and description, generate songs. Same services as <c>/api/music</c>.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Music)]
public sealed class MusicTools(PlaylistService playlists, AssemblyService assembly, DraftingService drafting, SongService songs, ICurrentAccount current)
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

    [McpServerTool(Name = "music_generate_song", Title = "Generate a song", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Generate a full song (vocals and accompaniment, WAV 48 kHz stereo) from lyrics with section tags such as [verse] and [chorus] and a style (genre, mood, instruments, voice), with the YuE2 model. It is licensed for non-commercial use only. It returns at once; a song takes many minutes. Poll music_list_songs until the state is Succeeded: the audio is then at mediaUrl.")]
    public Task<StartedJob> GenerateSong(
        [Description("Lyrics with section tags, at most 10000 characters. YuE2 sings English and Chinese best.")] string lyrics,
        [Description("Style tags: genre, mood, instruments, voice. At most 2000 characters.")] string style,
        [Description("Music model id. Omit for the first available one.")] string? model = null,
        [Description("An ABC score to follow. Omit to let the model write its own. Not with chain_of_thought 'off'.")] string? abc_score = null,
        [Description("'full' (default), 'melody' or 'off' (no planning, no score).")] string? chain_of_thought = null,
        [Description("Steps, 4 to 100. Default 30.")] int? steps = null,
        [Description("Guidance, 1 to 3. Omit for the model default.")] float? cfg = null,
        [Description("Seed for a repeatable result. Omit for a random one.")] long? seed = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var song = await songs.StartAsync(current.AccountId!.Value, new SongBody(model, lyrics, style, abc_score, chain_of_thought, steps, cfg, seed), ct);
            return new StartedJob(song.Id, song.TaskId, song.State.ToString());
        });

    [McpServerTool(Name = "music_list_songs", Title = "List songs", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the generated songs of the account, newest first, with their state and, once made, the URL of the audio.")]
    public Task<SongList> ListSongs(
        [Description("Only this state: Queued, Running, Succeeded, Failed or Cancelled.")] string? state = null,
        [Description("How many to return, 1 to 100. Default 20.")] int limit = 20,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
            new SongList([.. (await songs.ListAsync(current.AccountId!.Value, state, Math.Clamp(limit, 1, 100), 0, ct)).Select(x => new SongSummary(
                x.Id,
                x.ModelId,
                x.State.ToString(),
                x.Style,
                x.Lyrics,
                x.AbcScore,
                x.Seed,
                x.MediaId,
                Url(x.MediaId),
                x.DurationSeconds,
                x.ParentSongId,
                x.Error,
                x.CreatedAt))]));

    private static string? Url(Guid? media) => media is { } id ? $"/api/media/{id}" : null;
}
