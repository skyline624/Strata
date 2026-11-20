using System.Text;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public static class DraftEndpoints
{
    public sealed record SaveDraft(Guid AccountId, long Revision, JsonElement Content);
    private static bool Valid(string module, string key) =>
        module is "3d" or "image" or "video" or "music" or "search" or "llm" && key.Length is > 0 and <= 64 &&
        key.All(c => char.IsAsciiLetterOrDigit(c) || c is '.' or '-');

    public static void MapDraftEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/{module}/drafts").WithTags("Drafts").RequireConsole();
        group.MapGet("/{key}", async (string module, string key, BrainDbContext db, CancellationToken ct) =>
        {
            if (!Valid(module, key)) return Results.NotFound();
            var row = await db.Set<ProjectDraft>().SingleOrDefaultAsync(d => d.Key == module + "." + key, ct);
            return Results.Ok(new { revision = row?.Revision ?? 0, content = row is null ? null : JsonSerializer.Deserialize<JsonElement?>(row.Content) });
        });
        group.MapPut("/{key}", async (string module, string key, SaveDraft body, ICurrentAccount current, BrainDbContext db, CancellationToken ct) =>
        {
            if (!Valid(module, key)) return Results.NotFound();
            if (body.Content.ValueKind != JsonValueKind.Object || body.Revision is < 0 or >= long.MaxValue)
                return Results.BadRequest();
            var json = body.Content.GetRawText();
            if (Encoding.UTF8.GetByteCount(json) > 1024 * 1024) return Results.StatusCode(413);
            var account = current.AccountId!.Value;
            if (body.AccountId != account) return Results.Forbid();
            var name = module + "." + key;
            var changed = body.Revision == 0
                ? await db.Database.ExecuteSqlInterpolatedAsync($"INSERT INTO ProjectDrafts (AccountId, Key, Content, Revision) VALUES ({account}, {name}, {json}, 1) ON CONFLICT(AccountId, Key) DO NOTHING", ct)
                : await db.Set<ProjectDraft>().Where(d => d.Key == name && d.Revision == body.Revision)
                    .ExecuteUpdateAsync(u => u.SetProperty(d => d.Content, json).SetProperty(d => d.Revision, d => d.Revision + 1), ct);
            return changed == 1 ? Results.Ok(new { revision = body.Revision + 1 }) : Results.Conflict();
        });
    }
}
