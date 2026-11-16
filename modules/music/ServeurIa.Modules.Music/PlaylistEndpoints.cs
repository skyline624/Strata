using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Music;

/// <summary>The playlist routes under <c>/api/music</c>. The contract is described in <c>docs/modules/music.md</c>.</summary>
public static class PlaylistEndpoints
{
    /// <summary>A whole folder of tracks can be uploaded in one request.</summary>
    private const long MaxUploadBytes = 8L << 30;

    public static void MapPlaylistEndpoints(this RouteGroupBuilder music)
    {
        var group = music.MapGroup("/playlists");

        group.MapPost("/", async (CreatePlaylistBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
        {
            var playlist = await service.CreateAsync(current.AccountId!.Value, body, ct);
            return Results.Created($"/api/music/playlists/{playlist.Id}", Views.ToDto(playlist, [], withTracks: true));
        });

        group.MapGet("/", async (int? limit, int? offset, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
        {
            var (playlists, tracks) = await service.ListAsync(current.AccountId!.Value, limit, offset, ct);
            return playlists.Select(p => Views.ToDto(p, [.. tracks[p.Id]], withTracks: false));
        });

        group.MapGet("/{id:guid}", async (Guid id, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
        {
            var (playlist, tracks) = await service.GetAsync(current.AccountId!.Value, id, ct);
            return Views.ToDto(playlist, tracks, withTracks: true);
        });

        group.MapPatch("/{id:guid}", async (Guid id, PatchPlaylistBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            await Detail(service, current, await service.PatchAsync(current.AccountId!.Value, id, body, ct), ct));

        group.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
        {
            await service.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });

        group.MapPut("/{id:guid}/background", async (Guid id, MediaIdBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            await Detail(service, current, await service.SetBackgroundAsync(current.AccountId!.Value, id, body.MediaId, ct), ct));

        MapTracks(group);
        MapJobs(group);
    }

    private static void MapTracks(RouteGroupBuilder group)
    {
        group.MapGet("/{id:guid}/tracks", async (Guid id, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            (await service.TracksOfAsync(current.AccountId!.Value, id, ct)).Select(Views.ToDto));

        group.MapPost("/{id:guid}/tracks", async (Guid id, CreateTrackBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.AddTrackAsync(current.AccountId!.Value, id, body, ct)));

        // Many audio files at once (multipart, parts named "files"); "trackId" puts them all in one track as takes.
        group.MapPost("/{id:guid}/tracks/import", async (Guid id, HttpRequest request, ICurrentAccount current, ImportService imports, CancellationToken ct) =>
        {
            var form = await MusicErrors.ReadFormAsync(request, MaxUploadBytes, ct);
            if (form.Files.Count == 0)
            {
                throw new MusicException(400, "Send the audio files as multipart parts.");
            }

            Guid? trackId = form["trackId"].ToString() is { Length: > 0 } text ? Guid.TryParse(text, out var parsed) ? parsed : throw new MusicException(400, "'trackId' is not a valid id.") : null;
            return await imports.ImportUploadsAsync(current.AccountId!.Value, id, trackId, form.Files, ct);
        });

        // A folder of the server, for an administrator: its audio files are copied into the library.
        group.MapPost("/{id:guid}/tracks/import-folder", async (Guid id, ImportFolderBody body, ICurrentAccount current, ImportService imports, CancellationToken ct) =>
            current.Role != AccountRole.Admin
                ? Results.Problem(statusCode: 403, title: "Only an administrator can import a folder by its path on the server. Upload the files instead.")
                : Results.Ok(await imports.ImportFolderAsync(current.AccountId!.Value, id, body.Path ?? "", ct)));

        group.MapPut("/{id:guid}/tracks/order", async (Guid id, OrderBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.ReorderAsync(current.AccountId!.Value, id, body, ct)));

        group.MapPost("/{id:guid}/tracks/merge", async (Guid id, MergeTracksBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.MergeAsync(current.AccountId!.Value, id, body, ct)));

        group.MapPost("/{id:guid}/takes/move", async (Guid id, MoveTakeBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.MoveTakeAsync(current.AccountId!.Value, id, body, ct)));

        group.MapPatch("/{id:guid}/tracks/{trackId:guid}", async (Guid id, Guid trackId, PatchTrackBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.PatchTrackAsync(current.AccountId!.Value, id, trackId, body, ct)));

        group.MapDelete("/{id:guid}/tracks/{trackId:guid}", async (Guid id, Guid trackId, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.DeleteTrackAsync(current.AccountId!.Value, id, trackId, ct)));

        group.MapPut("/{id:guid}/tracks/{trackId:guid}/retained", async (Guid id, Guid trackId, MediaIdBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.SetRetainedAsync(current.AccountId!.Value, id, trackId, body.MediaId, ct)));

        group.MapPost("/{id:guid}/tracks/{trackId:guid}/takes", async (Guid id, Guid trackId, AddTakesBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.AddTakesAsync(current.AccountId!.Value, id, trackId, body.MediaIds ?? [], ct)));

        // The audio of a finished song becomes a new track.
        group.MapPost("/{id:guid}/tracks/from-song", async (Guid id, FromSongBody body, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.AddSongAsync(current.AccountId!.Value, id, body, ct)));

        group.MapDelete("/{id:guid}/tracks/{trackId:guid}/takes/{mediaId:guid}", async (Guid id, Guid trackId, Guid mediaId, ICurrentAccount current, PlaylistService service, CancellationToken ct) =>
            Tracks(await service.RemoveTakeAsync(current.AccountId!.Value, id, trackId, mediaId, ct)));
    }

    private static void MapJobs(RouteGroupBuilder group)
    {
        group.MapPost("/{id:guid}/assemble", async (Guid id, AssembleBody? body, ICurrentAccount current, AssemblyService service, PlaylistService playlists, CancellationToken ct) =>
            await Accepted(playlists, current, await service.StartAsync(current.AccountId!.Value, id, body ?? new AssembleBody(), ct), ct));

        group.MapPost("/{id:guid}/video", async (Guid id, VideoBody? body, ICurrentAccount current, VideoService service, PlaylistService playlists, CancellationToken ct) =>
            await Accepted(playlists, current, await service.StartAsync(current.AccountId!.Value, id, body ?? new VideoBody(), ct), ct));

        group.MapPost("/{id:guid}/draft", async (Guid id, DraftBody? body, ICurrentAccount current, DraftingService service, PlaylistService playlists, CancellationToken ct) =>
            await Accepted(playlists, current, await service.StartAsync(current.AccountId!.Value, id, body ?? new DraftBody(), ct), ct));

        // Made at once, without a task.
        group.MapPost("/{id:guid}/thumbnail", async (Guid id, ThumbnailBody? body, ICurrentAccount current, ThumbnailService service, PlaylistService playlists, CancellationToken ct) =>
            await Detail(playlists, current, await service.CreateAsync(current.AccountId!.Value, id, body ?? new ThumbnailBody(), ct), ct));
    }

    private static async Task<IResult> Accepted(PlaylistService service, ICurrentAccount current, Domain.Playlist playlist, CancellationToken ct) =>
        Results.Accepted($"/api/music/playlists/{playlist.Id}", await Detail(service, current, playlist, ct));

    private static async Task<PlaylistDto> Detail(PlaylistService service, ICurrentAccount current, Domain.Playlist playlist, CancellationToken ct) =>
        Views.ToDto(playlist, await service.TracksOfAsync(current.AccountId!.Value, playlist.Id, ct), withTracks: true);

    private static IEnumerable<TrackDto> Tracks(IReadOnlyList<Domain.PlaylistTrack> tracks) => tracks.Select(Views.ToDto);
}
