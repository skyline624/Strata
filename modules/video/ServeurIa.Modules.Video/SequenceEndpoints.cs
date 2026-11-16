using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

public static class SequenceEndpoints
{
    public static void MapSequenceEndpoints(this RouteGroupBuilder video)
    {
        var group = video.MapGroup("/sequences");

        group.MapPost("/", async (SequenceBody body, ICurrentAccount current, SequenceService service, CancellationToken ct) =>
            Accepted(await service.StartAsync(current.AccountId!.Value, body, ct)));

        group.MapPost("/{id:guid}/continue", async (Guid id, SequenceBody body, ICurrentAccount current, SequenceService service, CancellationToken ct) =>
            Accepted(await service.ContinueAsync(current.AccountId!.Value, id, body, ct)));

        group.MapGet("/", async (string? state, string? model, string? mode, Guid? parent, int? limit, int? offset, BrainDbContext db, CancellationToken ct) =>
        {
            var rows = db.Set<Sequence>().AsQueryable();
            if (state is { Length: > 0 })
            {
                var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new VideoException(400, "Unknown state.");
                rows = rows.Where(x => x.State == parsed);
            }

            if (mode is { Length: > 0 })
            {
                var parsed = Enum.TryParse<SequenceMode>(mode, ignoreCase: true, out var m) && Enum.IsDefined(m) ? m : throw new VideoException(400, "Unknown mode.");
                rows = rows.Where(x => x.Mode == parsed);
            }

            if (model is { Length: > 0 })
            {
                rows = rows.Where(x => x.ModelId == model);
            }

            if (parent is { } parentId)
            {
                rows = rows.Where(x => x.ParentSequenceId == parentId);
            }

            return (await Page(rows.OrderByDescending(x => x.CreatedAt), limit, offset).ToListAsync(ct)).Select(Views.ToDto);
        });

        group.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<Sequence>().FirstOrDefaultAsync(s => s.Id == id, ct) is { } s ? Results.Ok(Views.ToDto(s)) : NotFound());

        // An unfinished sequence is cancelled first, which frees the engine. Its video stays in the library.
        group.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, ITaskService tasks, CancellationToken ct) =>
        {
            if (await db.Set<Sequence>().FirstOrDefaultAsync(s => s.Id == id, ct) is not { } sequence)
            {
                return NotFound();
            }

            await tasks.CancelAsync(sequence.TaskId, ct);
            db.Remove(sequence);
            await db.SaveChangesAsync(ct);
            return Results.NoContent();
        });

        var montages = video.MapGroup("/montages");

        montages.MapPost("/", async (MontageBody body, ICurrentAccount current, MontageService service, CancellationToken ct) =>
        {
            var montage = await service.StartAsync(current.AccountId!.Value, body, ct);
            return Results.Accepted($"/api/video/montages/{montage.Id}", Views.ToDto(montage));
        });

        montages.MapGet("/", async (int? limit, int? offset, BrainDbContext db, CancellationToken ct) =>
            (await Page(db.Set<Montage>().OrderByDescending(m => m.CreatedAt), limit, offset).ToListAsync(ct)).Select(Views.ToDto));

        montages.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<Montage>().FirstOrDefaultAsync(m => m.Id == id, ct) is { } m ? Results.Ok(Views.ToDto(m)) : NotFound());

        montages.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, ITaskService tasks, CancellationToken ct) =>
        {
            if (await db.Set<Montage>().FirstOrDefaultAsync(m => m.Id == id, ct) is not { } montage)
            {
                return NotFound();
            }

            await tasks.CancelAsync(montage.TaskId, ct);
            db.Remove(montage);
            await db.SaveChangesAsync(ct);
            return Results.NoContent();
        });
    }

    /// <summary>Offset paging shared by the lists: 50 rows by default, 200 at most.</summary>
    internal static IQueryable<T> Page<T>(IQueryable<T> rows, int? limit, int? offset) =>
        rows.Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200));

    internal static IResult NotFound() => Results.Problem(statusCode: 404, title: "Not found");

    private static IResult Accepted(Sequence sequence) => Results.Accepted($"/api/video/sequences/{sequence.Id}", Views.ToDto(sequence));
}
