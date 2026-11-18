using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

internal static class MediaGroupEndpoints
{
    internal sealed record Edit(string Name, Guid[] MediaIds, long Revision);

    public static void Map(RouteGroupBuilder media)
    {
        var groups = media.MapGroup("/groups");
        groups.MapGet("/", async (BrainDbContext db, CancellationToken ct) =>
            await db.Set<MediaGroup>().OrderBy(g => g.Name).ThenBy(g => g.Id).Select(g =>
                new { g.Id, g.Name, g.Revision, MediaIds = g.Items.OrderBy(i => i.Position).Select(i => i.MediaId).ToList() }).ToListAsync(ct));
        groups.MapPut("/{id:guid}", async (Guid id, Edit body, ICurrentAccount account, BrainDbContext db, CancellationToken ct) =>
        {
            if (id == Guid.Empty || string.IsNullOrWhiteSpace(body.Name) || body.Name.Trim().Length > 120 ||
                body.MediaIds is null or { Length: > 1000 } || body.MediaIds.Distinct().Count() != body.MediaIds.Length ||
                body.Revision is < 0 or >= long.MaxValue)
                return Results.BadRequest();
            await using var transaction = await db.Database.BeginTransactionAsync(ct);
            if (await db.Set<MediaAsset>().CountAsync(a => body.MediaIds.Contains(a.Id), ct) != body.MediaIds.Length)
                return Results.NotFound();
            var group = await db.Set<MediaGroup>().Include(g => g.Items).FirstOrDefaultAsync(g => g.Id == id, ct);
            if ((group?.Revision ?? 0) != body.Revision) return Results.Conflict();
            if (group is null)
            {
                if (await db.Set<MediaGroup>().IgnoreQueryFilters().AnyAsync(g => g.Id == id, ct)) return Results.NotFound();
                group = new MediaGroup { Id = id, Name = body.Name.Trim(), AccountId = account.AccountId!.Value };
                db.Add(group);
            }
            group.Name = body.Name.Trim();
            group.Revision++;
            var positions = body.MediaIds.Select((mediaId, position) => (mediaId, position)).ToDictionary(x => x.mediaId, x => x.position);
            foreach (var item in group.Items.ToArray())
            {
                if (positions.Remove(item.MediaId, out var pos)) item.Position = pos;
                else db.Remove(item);
            }
            foreach (var (mediaId, pos) in positions)
                group.Items.Add(new MediaGroupItem { MediaId = mediaId, Position = pos });
            await db.SaveChangesAsync(ct);
            await transaction.CommitAsync(ct);
            return Results.Ok(new { group.Id, group.Revision });
        });
        groups.MapDelete("/{id:guid}", async (Guid id, long revision, BrainDbContext db, CancellationToken ct) =>
            await db.Set<MediaGroup>().Where(g => g.Id == id && g.Revision == revision).ExecuteDeleteAsync(ct) == 1
                ? Results.NoContent() : Results.NotFound());
    }
}
