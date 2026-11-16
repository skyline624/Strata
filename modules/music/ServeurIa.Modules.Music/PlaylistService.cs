using System.Globalization;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>
/// Playlists and their tracks: creating, editing, and regrouping takes (move a take, merge tracks, reorder). Every method takes
/// the account explicitly, so requests, MCP tools and background tasks use it the same way. A playlist of another account is "not found".
/// </summary>
public sealed class PlaylistService(IServiceScopeFactory scopes, ITaskService tasks, TimeProvider time)
{
    public static readonly string[] Formats = ["mp3", "wav"];

    public async Task<Playlist> CreateAsync(Guid accountId, CreatePlaylistBody body, CancellationToken ct)
    {
        var name = Chapters.OneLine(body.Name ?? "");
        if (name.Length == 0 || name.Length > 100)
        {
            throw new MusicException(400, "A playlist needs a name of 1 to 100 characters.");
        }

        var now = time.GetUtcNow();
        var playlist = new Playlist
        {
            AccountId = accountId,
            Name = name,
            Source = body.Source?.Trim() ?? "",
            AssemblyFormat = Format(body.Format) ?? "mp3",
            FadeSeconds = Fade(body.FadeSeconds) ?? 0,
            CreatedAt = now,
            UpdatedAt = now,
        };
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        db.Add(playlist);
        await db.SaveChangesAsync(ct);
        return playlist;
    }

    public async Task<(IReadOnlyList<Playlist> Playlists, ILookup<Guid, PlaylistTrack> Tracks)> ListAsync(Guid accountId, int? limit, int? offset, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var page = await db.Set<Playlist>().OwnedBy(accountId).OrderByDescending(p => p.UpdatedAt)
            .Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200)).ToListAsync(ct);
        var ids = page.Select(p => p.Id).ToList();
        var tracks = await db.Set<PlaylistTrack>().OwnedBy(accountId).Where(t => ids.Contains(t.PlaylistId)).ToListAsync(ct);
        return (page, tracks.ToLookup(t => t.PlaylistId));
    }

    public async Task<(Playlist Playlist, IReadOnlyList<PlaylistTrack> Tracks)> GetAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        return (await FindAsync(db, accountId, id, ct), await TracksAsync(db, accountId, id, ct));
    }

    public async Task<Playlist> PatchAsync(Guid accountId, Guid id, PatchPlaylistBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var p = await FindAsync(db, accountId, id, ct);
        if (body.Name is not null)
        {
            var name = Chapters.OneLine(body.Name);
            p.Name = name.Length is > 0 and <= 100 ? name : throw new MusicException(400, "A playlist needs a name of 1 to 100 characters.");
        }

        p.Source = body.Source?.Trim() ?? p.Source;
        p.AssemblyFormat = Format(body.Format) ?? p.AssemblyFormat;
        p.FadeSeconds = Fade(body.FadeSeconds) ?? p.FadeSeconds;
        p.ChaptersText = body.ChaptersText?.Trim() ?? p.ChaptersText;
        p.VideoTitle = Limited(body.VideoTitle, 200, "videoTitle") ?? p.VideoTitle;
        p.Description = Limited(body.Description, 5000, "description") ?? p.Description;
        p.ScenePrompt = Limited(body.ScenePrompt, 2000, "scenePrompt") ?? p.ScenePrompt;
        p.MotionPrompt = Limited(body.MotionPrompt, 2000, "motionPrompt") ?? p.MotionPrompt;
        p.LoopMode = LoopMode(body.LoopMode) ?? p.LoopMode;
        p.LoopFadeSeconds = LoopFade(body.LoopFadeSeconds) ?? p.LoopFadeSeconds;
        p.ThumbnailTitle = body.ThumbnailTitle is null ? p.ThumbnailTitle : Chapters.OneLine(body.ThumbnailTitle);
        p.ThumbnailSubtitle = body.ThumbnailSubtitle is null ? p.ThumbnailSubtitle : Chapters.OneLine(body.ThumbnailSubtitle);
        // One check for the four thumbnail fields, on the values that would be stored.
        if (body.ThumbnailTitle is not null || body.ThumbnailSubtitle is not null || body.ThumbnailColor is not null || body.ThumbnailPosition is not null)
        {
            var spec = ThumbnailRenderer.Validate(p.ThumbnailTitle.Length > 0 ? p.ThumbnailTitle : "x", p.ThumbnailSubtitle, body.ThumbnailColor ?? p.ThumbnailColor, body.ThumbnailPosition ?? p.ThumbnailPosition);
            (p.ThumbnailColor, p.ThumbnailPosition) = (spec.Color, spec.Position);
        }

        p.UpdatedAt = time.GetUtcNow();
        await db.SaveChangesAsync(ct);
        return p;
    }

    /// <summary>Running jobs are cancelled first. The files stay in the library.</summary>
    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var p = await FindAsync(db, accountId, id, ct);
        foreach (var task in new[] { p.AssemblyTaskId, p.VideoTaskId, p.DraftTaskId }.OfType<Guid>())
        {
            await tasks.CancelAsync(task, ct);
        }

        db.RemoveRange(await TracksAsync(db, accountId, id, ct));
        db.Remove(p);
        await db.SaveChangesAsync(ct);
    }

    /// <summary>Sets or clears the background, an image or a video of the library.</summary>
    public async Task<Playlist> SetBackgroundAsync(Guid accountId, Guid id, Guid? mediaId, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var p = await FindAsync(db, accountId, id, ct);
        if (mediaId is { } media)
        {
            var row = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == media, ct) ?? throw new MusicException(404, $"Media {media} not found.");
            if (row.Kind == MediaKind.Audio)
            {
                throw new MusicException(400, "The background must be an image or a video.");
            }
        }

        p.BackgroundMediaId = mediaId;
        p.UpdatedAt = time.GetUtcNow();
        await db.SaveChangesAsync(ct);
        return p;
    }

    // ---- tracks ----

    public async Task<IReadOnlyList<PlaylistTrack>> TracksOfAsync(Guid accountId, Guid playlistId, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        _ = await FindAsync(db, accountId, playlistId, ct);
        return await TracksAsync(db, accountId, playlistId, ct);
    }

    public async Task<IReadOnlyList<PlaylistTrack>> AddTrackAsync(Guid accountId, Guid playlistId, CreateTrackBody body, CancellationToken ct)
    {
        var title = Chapters.OneLine(body.Title ?? "");
        if (title.Length == 0)
        {
            throw new MusicException(400, "A track needs a title.");
        }

        return await EditAsync(accountId, playlistId, (_, tracks) =>
        {
            tracks.Add(new PlaylistTrack
            {
                AccountId = accountId,
                PlaylistId = playlistId,
                Position = tracks.Count,
                Title = TitleOf(title),
                OriginalTitle = Chapters.OneLine(body.OriginalTitle ?? ""),
                Artist = Chapters.OneLine(body.Artist ?? ""),
                Notes = body.Notes?.Trim() ?? "",
            });
            return Task.CompletedTask;
        }, ct);
    }

    public async Task<IReadOnlyList<PlaylistTrack>> PatchTrackAsync(Guid accountId, Guid playlistId, Guid trackId, PatchTrackBody body, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (_, tracks) =>
        {
            var t = Track(tracks, trackId);
            if (body.Title is not null)
            {
                var title = Chapters.OneLine(body.Title);
                t.Title = title.Length > 0 ? TitleOf(title) : throw new MusicException(400, "A track needs a title.");
            }

            t.OriginalTitle = body.OriginalTitle is null ? t.OriginalTitle : Chapters.OneLine(body.OriginalTitle);
            t.Artist = body.Artist is null ? t.Artist : Chapters.OneLine(body.Artist);
            t.Notes = body.Notes?.Trim() ?? t.Notes;
            return Task.CompletedTask;
        }, ct);

    /// <summary>The track goes; its takes stay in the library.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> DeleteTrackAsync(Guid accountId, Guid playlistId, Guid trackId, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (db, tracks) =>
        {
            db.Remove(Track(tracks, trackId));
            tracks.RemoveAll(t => t.Id == trackId);
            return Task.CompletedTask;
        }, ct);

    /// <summary>Retains one of the takes of a track for the assembly (null: none).</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> SetRetainedAsync(Guid accountId, Guid playlistId, Guid trackId, Guid? mediaId, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (_, tracks) =>
        {
            var t = Track(tracks, trackId);
            t.RetainedTakeMediaId = mediaId is { } m && !t.Takes.Contains(m) ? throw new MusicException(400, "Only a take of this track can be retained.") : mediaId;
            return Task.CompletedTask;
        }, ct);

    /// <summary>Adds library audio files to a track. The first take of a track is retained until another one is chosen.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> AddTakesAsync(Guid accountId, Guid playlistId, Guid trackId, IReadOnlyList<Guid> mediaIds, CancellationToken ct)
    {
        if (mediaIds.Count == 0)
        {
            throw new MusicException(400, "'mediaIds' is empty.");
        }

        return await EditAsync(accountId, playlistId, async (db, tracks) =>
        {
            var t = Track(tracks, trackId);
            foreach (var id in mediaIds.Distinct())
            {
                var row = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == id, ct) ?? throw new MusicException(404, $"Media {id} not found.");
                if (row.Kind != MediaKind.Audio)
                {
                    throw new MusicException(400, $"Media {id} is {row.Kind.ToString().ToLowerInvariant()}, a take must be audio.");
                }

                AddTake(t, id);
            }
        }, ct);
    }

    /// <summary>A new track at the end whose only take is the audio of a finished song; its style is the notes of the track.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> AddSongAsync(Guid accountId, Guid playlistId, FromSongBody body, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, async (db, tracks) =>
        {
            var song = await db.Set<Song>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == body.SongId, ct) ?? throw new MusicException(404, "Song not found.");
            if (song.MediaId is not { } mediaId)
            {
                throw new MusicException(409, $"This song has no audio yet (state {song.State}).");
            }

            var title = Chapters.OneLine(body.Title ?? "");
            var track = new PlaylistTrack
            {
                AccountId = accountId,
                PlaylistId = playlistId,
                Position = tracks.Count,
                Title = TitleOf(title.Length > 0 ? title : SongService.DefaultTitle(song)),
                Notes = song.Style,
            };
            AddTake(track, mediaId);
            tracks.Add(track);
        }, ct);

    public async Task<IReadOnlyList<PlaylistTrack>> RemoveTakeAsync(Guid accountId, Guid playlistId, Guid trackId, Guid mediaId, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (_, tracks) =>
        {
            var t = Track(tracks, trackId);
            var takes = t.Takes;
            if (!takes.Remove(mediaId))
            {
                throw new MusicException(404, "This track has no such take.");
            }

            t.Takes = takes;
            t.RetainedTakeMediaId = t.RetainedTakeMediaId == mediaId ? null : t.RetainedTakeMediaId;
            return Task.CompletedTask;
        }, ct);

    /// <summary>Moves a take to another track. The track it leaves is removed when that was its last take.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> MoveTakeAsync(Guid accountId, Guid playlistId, MoveTakeBody body, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (db, tracks) =>
        {
            var target = Track(tracks, body.ToTrackId);
            var source = tracks.FirstOrDefault(t => t.Takes.Contains(body.MediaId)) ?? throw new MusicException(404, "No track of this playlist has this take.");
            if (source.Id != target.Id)
            {
                MoveOne(source, target, body.MediaId);
                RemoveIfEmpty(db, tracks, source);
            }

            return Task.CompletedTask;
        }, ct);

    /// <summary>Moves every take of <c>trackIds</c> into <c>intoTrackId</c> and removes those tracks. The target keeps its own title and retained take.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> MergeAsync(Guid accountId, Guid playlistId, MergeTracksBody body, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (db, tracks) =>
        {
            var target = Track(tracks, body.IntoTrackId);
            var sources = (body.TrackIds ?? []).Distinct().Where(id => id != target.Id).Select(id => Track(tracks, id)).ToList();
            if (sources.Count == 0)
            {
                throw new MusicException(400, "'trackIds' must name at least one other track.");
            }

            foreach (var source in sources)
            {
                foreach (var take in source.Takes)
                {
                    MoveOne(source, target, take);
                }

                db.Remove(source);
                tracks.Remove(source);
            }

            return Task.CompletedTask;
        }, ct);

    /// <summary>The new order of the tracks: every track of the playlist, once.</summary>
    public async Task<IReadOnlyList<PlaylistTrack>> ReorderAsync(Guid accountId, Guid playlistId, OrderBody body, CancellationToken ct) =>
        await EditAsync(accountId, playlistId, (_, tracks) =>
        {
            var order = body.TrackIds ?? [];
            if (order.Count != tracks.Count || order.Distinct().Count() != order.Count || order.Any(id => tracks.All(t => t.Id != id)))
            {
                throw new MusicException(400, "'trackIds' must list every track of the playlist exactly once.");
            }

            tracks.Sort((a, b) => order.IndexOf(a.Id).CompareTo(order.IndexOf(b.Id)));
            return Task.CompletedTask;
        }, ct);

    /// <summary>
    /// Runs a change on the tracks (in order, in a list the change may add to or remove from) and saves: positions are renumbered
    /// from 0 and the playlist is touched. Returns the tracks in order.
    /// </summary>
    internal async Task<IReadOnlyList<PlaylistTrack>> EditAsync(Guid accountId, Guid playlistId, Func<BrainDbContext, List<PlaylistTrack>, Task> change, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var playlist = await FindAsync(db, accountId, playlistId, ct);
        var tracks = (await TracksAsync(db, accountId, playlistId, ct)).ToList();
        var known = tracks.ToHashSet();
        await change(db, tracks);
        foreach (var added in tracks.Where(t => !known.Contains(t)))
        {
            db.Add(added);
        }

        for (var i = 0; i < tracks.Count; i++)
        {
            tracks[i].Position = i;
        }

        playlist.UpdatedAt = time.GetUtcNow();
        await db.SaveChangesAsync(ct);
        return tracks;
    }

    /// <summary>Adds a take (once). The first take of a track is retained, until another one is chosen.</summary>
    internal static void AddTake(PlaylistTrack track, Guid mediaId, bool retainFirst = true)
    {
        var takes = track.Takes;
        if (takes.Contains(mediaId))
        {
            return;
        }

        takes.Add(mediaId);
        track.Takes = takes;
        if (retainFirst)
        {
            track.RetainedTakeMediaId ??= mediaId;
        }
    }

    internal static string? Format(string? format) =>
        format is null ? null : Formats.Contains(format.ToLowerInvariant()) ? format.ToLowerInvariant() : throw new MusicException(400, "The format is mp3 or wav.");

    internal static double? Fade(double? seconds) =>
        seconds is null ? null : double.IsFinite(seconds.Value) && seconds is >= 0 and <= Chapters.MaxFadeSeconds ? seconds : throw new MusicException(400, $"The fade is between 0 and {Chapters.MaxFadeSeconds:0} seconds.");

    internal static string? LoopMode(string? mode) =>
        mode is null ? null : PlaylistFfmpeg.LoopModes.Contains(mode.ToLowerInvariant()) ? mode.ToLowerInvariant() : throw new MusicException(400, "The loop mode is xfade, pingpong or plain.");

    internal static double? LoopFade(double? seconds) =>
        seconds is null ? null : double.IsFinite(seconds.Value) && seconds is >= 0 and <= 3 ? seconds : throw new MusicException(400, "The loop fade is between 0 and 3 seconds.");

    internal static string TitleOf(string title) =>
        title.Length <= Chapters.MaxTitleLength ? title : throw new MusicException(400, $"A title has at most {Chapters.MaxTitleLength} characters.");

    internal static async Task<Playlist> FindAsync(BrainDbContext db, Guid accountId, Guid id, CancellationToken ct) =>
        await db.Set<Playlist>().OwnedBy(accountId).FirstOrDefaultAsync(p => p.Id == id, ct) ?? throw new MusicException(404, "Playlist not found.");

    internal static async Task<IReadOnlyList<PlaylistTrack>> TracksAsync(BrainDbContext db, Guid accountId, Guid playlistId, CancellationToken ct) =>
        await db.Set<PlaylistTrack>().OwnedBy(accountId).Where(t => t.PlaylistId == playlistId).OrderBy(t => t.Position).ToListAsync(ct);

    private static PlaylistTrack Track(List<PlaylistTrack> tracks, Guid id) =>
        tracks.FirstOrDefault(t => t.Id == id) ?? throw new MusicException(404, "Track not found.");

    private static string? Limited(string? text, int max, string name) =>
        text is null ? null : text.Length <= max ? text.Trim() : throw new MusicException(400, $"'{name}' has at most {max.ToString(CultureInfo.InvariantCulture)} characters.");

    /// <summary>Moves one take; the retained take follows only when the target has none.</summary>
    private static void MoveOne(PlaylistTrack from, PlaylistTrack to, Guid mediaId)
    {
        var takes = from.Takes;
        takes.Remove(mediaId);
        from.Takes = takes;
        var wasRetained = from.RetainedTakeMediaId == mediaId;
        from.RetainedTakeMediaId = wasRetained ? null : from.RetainedTakeMediaId;
        AddTake(to, mediaId, retainFirst: false);
        if (wasRetained && to.RetainedTakeMediaId is null)
        {
            to.RetainedTakeMediaId = mediaId;
        }
    }

    private static void RemoveIfEmpty(BrainDbContext db, List<PlaylistTrack> tracks, PlaylistTrack track)
    {
        if (track.Takes.Count == 0)
        {
            db.Remove(track);
            tracks.Remove(track);
        }
    }
}
