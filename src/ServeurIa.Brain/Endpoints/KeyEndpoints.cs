using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record CreateKeyRequest(string? Name, string[]? Scopes);

public sealed record KeyDto(Guid Id, string Name, string Prefix, string[] Scopes, DateTimeOffset CreatedAt, DateTimeOffset? LastUsedAt, DateTimeOffset? RevokedAt)
{
    public static KeyDto From(ApiKey k) => new(k.Id, k.Name, k.Prefix, k.Scopes, k.CreatedAt, k.LastUsedAt, k.RevokedAt);
}

/// <summary>The only response that ever carries the secret.</summary>
public sealed record CreatedKeyDto(KeyDto Key, string Secret);

public static class KeyEndpoints
{
    public static RouteGroupBuilder MapKeyEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/keys").WithTags("Keys").RequireConsole();

        group.MapGet("/", async (BrainDbContext db, ICurrentAccount current, CancellationToken ct) =>
            (await db.ApiKeys.AsNoTracking()
                .Where(k => k.AccountId == current.AccountId)
                .OrderBy(k => k.CreatedAt)
                .ToListAsync(ct)).Select(KeyDto.From));

        group.MapPost("/", async Task<Results<Created<CreatedKeyDto>, ValidationProblem>> (
            CreateKeyRequest request,
            BrainDbContext db,
            ICurrentAccount current,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var errors = new Dictionary<string, string[]>();
            if (string.IsNullOrWhiteSpace(request.Name))
            {
                errors["name"] = ["name is required"];
            }

            var scopes = request.Scopes?.Distinct().ToArray() ?? [];
            if (scopes.Length == 0 || scopes.Any(s => !Scopes.All.Contains(s)))
            {
                errors["scopes"] = [$"scopes must be a non-empty subset of: {string.Join(", ", Scopes.All)}"];
            }
            else if (scopes.Contains(Scopes.Admin) && current.Role != AccountRole.Admin)
            {
                errors["scopes"] = ["only an admin can create a key with the admin scope"];
            }
            else if (scopes.Contains(Scopes.Osint) && current.Role != AccountRole.Admin)
            {
                errors["scopes"] = ["only an admin can create a key with the osint scope"];
            }

            if (errors.Count > 0)
            {
                return TypedResults.ValidationProblem(errors);
            }

            var secret = ApiKeySecret.Generate();
            var key = new ApiKey
            {
                AccountId = current.AccountId!.Value,
                Name = request.Name!.Trim(),
                Prefix = ApiKeySecret.Prefix(secret),
                Hash = ApiKeySecret.Hash(secret),
                Scopes = scopes,
                CreatedAt = time.GetUtcNow(),
            };
            db.ApiKeys.Add(key);
            db.Audit(time, key.AccountId, "key.create", $"{key.Name} [{string.Join(',', scopes)}]");
            await db.SaveChangesAsync(ct);
            return TypedResults.Created($"/api/keys/{key.Id}", new CreatedKeyDto(KeyDto.From(key), secret));
        });

        group.MapDelete("/{id:guid}", async Task<Results<NoContent, NotFound>> (
            Guid id,
            BrainDbContext db,
            ICurrentAccount current,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var key = await db.ApiKeys.FirstOrDefaultAsync(k => k.Id == id && k.AccountId == current.AccountId, ct);
            if (key is null)
            {
                return TypedResults.NotFound();
            }

            key.RevokedAt ??= time.GetUtcNow();
            db.Audit(time, key.AccountId, "key.revoke", key.Name);
            await db.SaveChangesAsync(ct);
            return TypedResults.NoContent();
        });

        return api;
    }
}
