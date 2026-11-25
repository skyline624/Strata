using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Search.Agent;
using ServeurIa.Modules.Search.Domain;

namespace ServeurIa.Modules.Search;

public static class SearchEndpoints
{
    public static void MapSearchEndpoints(this RouteGroupBuilder search)
    {
        search.MapPost("/query", async (QueryBody body, SearchService service, CancellationToken ct) =>
            await service.QueryAsync(body, ct));

        search.MapPost("/fetch", async (FetchBody body, ICurrentAccount current, SearchService service, CancellationToken ct) =>
            await service.FetchAsync(body, current.AccountId?.ToString("N"), ct));

        search.MapGet("/health", async (SearchService service, CancellationToken ct) => await service.HealthAsync(ct));

        var settings = search.MapGroup("/settings").RequireAuthorization(Scopes.Policy(Scopes.Admin));
        settings.MapGet("/", async (SearchSettingsService store, SearchService service, CancellationToken ct) =>
            new { settings = await store.GetAsync(ct), engines = (await service.HealthAsync(ct)).Searxng.Engines });
        settings.MapPut("/", async (SearchSettings body, SearchSettingsService store, CancellationToken ct) =>
            await store.SetAsync(body, ct));

        var research = search.MapGroup("/research");
        research.MapPost("/", async (ResearchBody body, ICurrentAccount current, ResearchService service, CancellationToken ct) =>
        {
            var started = await service.StartAsync(current.AccountId!.Value, body, ct);
            return Results.Accepted($"/api/search/research/{started.Id}", Views.ToDto(started));
        });

        research.MapGet("/", async (string? state, int? limit, int? offset, BrainDbContext db, CancellationToken ct) =>
        {
            var rows = db.Set<Research>().Where(r => r.SessionRootId == null);
            if (state is { Length: > 0 })
            {
                var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new SearchException(400, "Unknown state.");
                rows = rows.Where(x => x.State == parsed);
            }

            // Offset paging: 50 rows by default, 200 at most.
            var page = rows.OrderByDescending(x => x.CreatedAt).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200));
            return (await page.ToListAsync(ct)).Select(Views.ToDto);
        });

        research.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<Research>().AsNoTracking().FirstOrDefaultAsync(r => r.Id == id, ct) is { } r ? Results.Ok(Views.ToDto(r)) : Results.Problem(statusCode: 404, title: "Not found"));

        research.MapGet("/{id:guid}/session", async (Guid id, ICurrentAccount current, ResearchService service, CancellationToken ct) =>
            (await service.SessionAsync(current.AccountId!.Value, id, ct)).Select(Views.ToDto));

        research.MapPost("/{id:guid}/follow-ups", async (Guid id, ResearchBody body, ICurrentAccount current, ResearchService service, CancellationToken ct) =>
        {
            var started = await service.FollowUpAsync(current.AccountId!.Value, id, body, ct);
            return Results.Accepted($"/api/search/research/{started.Id}", Views.ToDto(started));
        });

        research.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, ResearchService service, CancellationToken ct) =>
        {
            await service.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });
    }
}
