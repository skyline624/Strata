using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Image.Domain;

namespace ServeurIa.Modules.Image;

public static class GenerationEndpoints
{
    public static void MapGenerationEndpoints(this RouteGroupBuilder image)
    {
        var group = image.MapGroup("/generations");

        group.MapPost("/", async (GenerationBody body, ICurrentAccount current, GenerationService service, CancellationToken ct) =>
        {
            var generation = await service.StartAsync(current.AccountId!.Value, body, ct);
            return Results.Accepted($"/api/image/generations/{generation.Id}", Views.ToDto(generation));
        });

        group.MapGet("/", async (string? state, string? model, int? limit, int? offset, BrainDbContext db, CancellationToken ct) =>
        {
            var rows = db.Set<Generation>().AsQueryable();
            if (state is { Length: > 0 })
            {
                var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new ImageException(400, "Unknown state.");
                rows = rows.Where(x => x.State == parsed);
            }

            if (model is { Length: > 0 })
            {
                rows = rows.Where(x => x.ModelId == model);
            }

            // Offset paging: 50 rows by default, 200 at most.
            var page = rows.OrderByDescending(x => x.CreatedAt).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200));
            return (await page.ToListAsync(ct)).Select(Views.ToDto);
        });

        group.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<Generation>().FirstOrDefaultAsync(g => g.Id == id, ct) is { } g ? Results.Ok(Views.ToDto(g)) : NotFound());

        group.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, GenerationService service, CancellationToken ct) =>
        {
            await service.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });

        group.MapDelete("/{id:guid}/images/{mediaId:guid}", async (Guid id, Guid mediaId, ICurrentAccount current, GenerationService service, CancellationToken ct) =>
        {
            await service.DeleteImageAsync(current.AccountId!.Value, id, mediaId, ct);
            return Results.NoContent();
        });
    }

    private static IResult NotFound() => Results.Problem(statusCode: 404, title: "Not found");
}
