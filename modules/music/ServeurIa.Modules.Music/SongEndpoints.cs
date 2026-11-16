using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Music;

/// <summary>The song routes under <c>/api/music</c>. The contract is described in <c>docs/modules/music.md</c>.</summary>
public static class SongEndpoints
{
    public static void MapSongEndpoints(this RouteGroupBuilder music)
    {
        music.MapGet("/models", (MusicModels models, CancellationToken ct) => models.ListAsync(ct));

        var songs = music.MapGroup("/songs");

        songs.MapPost("/", async (SongBody body, ICurrentAccount current, SongService service, CancellationToken ct) =>
            Accepted(await service.StartAsync(current.AccountId!.Value, body, ct)));

        songs.MapGet("/", async (string? state, int? limit, int? offset, ICurrentAccount current, SongService service, CancellationToken ct) =>
            (await service.ListAsync(current.AccountId!.Value, state, limit, offset, ct)).Select(SongViews.ToDto));

        songs.MapGet("/{id:guid}", async (Guid id, ICurrentAccount current, SongService service, CancellationToken ct) =>
            SongViews.ToDto(await service.GetAsync(current.AccountId!.Value, id, ct)));

        songs.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, SongService service, CancellationToken ct) =>
        {
            await service.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });

        songs.MapPost("/{id:guid}/vary", async (Guid id, VaryBody? body, ICurrentAccount current, SongService service, CancellationToken ct) =>
            Accepted(await service.VaryAsync(current.AccountId!.Value, id, body ?? new VaryBody(), ct)));

        // The score alone: a task, whose result holds the ABC text.
        music.MapPost("/scores", async (ScoreBody body, ICurrentAccount current, SongService service, CancellationToken ct) =>
        {
            var task = await service.StartScoreAsync(current.AccountId!.Value, body, ct);
            return Results.Accepted($"/api/tasks/{task.Id}", new ScoreStartedDto(task.Id, task.State.ToString()));
        });
    }

    private static IResult Accepted(Domain.Song song) => Results.Accepted($"/api/music/songs/{song.Id}", SongViews.ToDto(song));
}
