using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record CreateAccountRequest(string? UserName, string? Password, AccountRole Role = AccountRole.User);

public sealed record UpdateAccountRequest(AccountRole? Role, string? Password, bool? Disabled);

public static class AccountEndpoints
{
    public static RouteGroupBuilder MapAccountEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/accounts").WithTags("Accounts").RequireScope(Scopes.Admin);

        group.MapGet("/", async (BrainDbContext db, CancellationToken ct) =>
            (await db.Accounts.AsNoTracking().OrderBy(a => a.CreatedAt).ToListAsync(ct)).Select(AccountDto.From));

        group.MapPost("/", async Task<Results<Created<AccountDto>, ValidationProblem, ProblemHttpResult>> (
            CreateAccountRequest request,
            BrainDbContext db,
            IPasswordHasher<Account> hasher,
            ICurrentAccount current,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var errors = AuthEndpoints.ValidateCredentials(new Credentials(request.UserName, request.Password));
            if (errors.Count > 0)
            {
                return TypedResults.ValidationProblem(errors);
            }

            var userName = request.UserName!.Trim();
            if (await db.Accounts.AnyAsync(a => a.UserName == userName, ct))
            {
                return TypedResults.Problem(statusCode: StatusCodes.Status409Conflict, title: "User name already taken");
            }

            var account = new Account { UserName = userName, Role = request.Role, CreatedAt = time.GetUtcNow() };
            account.PasswordHash = hasher.HashPassword(account, request.Password!);
            db.Accounts.Add(account);
            db.Audit(time, current.AccountId, "account.create", userName);
            await db.SaveChangesAsync(ct);
            return TypedResults.Created($"/api/accounts/{account.Id}", AccountDto.From(account));
        });

        group.MapPut("/{id:guid}", async Task<Results<Ok<AccountDto>, NotFound, ValidationProblem, ProblemHttpResult>> (
            Guid id,
            UpdateAccountRequest request,
            BrainDbContext db,
            IPasswordHasher<Account> hasher,
            ICurrentAccount current,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var account = await db.Accounts.FirstOrDefaultAsync(a => a.Id == id, ct);
            if (account is null)
            {
                return TypedResults.NotFound();
            }

            if (id == current.AccountId && (request.Disabled == true || request.Role is not null and not AccountRole.Admin))
            {
                return TypedResults.Problem(statusCode: StatusCodes.Status409Conflict, title: "You cannot disable or demote your own account");
            }

            if (request.Password is not null)
            {
                if (request.Password.Length < AuthEndpoints.MinPasswordLength)
                {
                    return TypedResults.ValidationProblem(new Dictionary<string, string[]> { ["password"] = [$"password must have at least {AuthEndpoints.MinPasswordLength} characters"] });
                }

                account.PasswordHash = hasher.HashPassword(account, request.Password);
            }

            account.Role = request.Role ?? account.Role;
            if (request.Disabled is { } disabled)
            {
                account.DisabledAt = disabled ? account.DisabledAt ?? time.GetUtcNow() : null;
            }

            db.Audit(time, current.AccountId, "account.update", account.UserName);
            await db.SaveChangesAsync(ct);
            return TypedResults.Ok(AccountDto.From(account));
        });

        // Removes the account with its keys, tasks and licence acceptances (cascade).
        group.MapDelete("/{id:guid}", async Task<Results<NoContent, NotFound, ProblemHttpResult>> (
            Guid id,
            BrainDbContext db,
            ICurrentAccount current,
            TimeProvider time,
            CancellationToken ct) =>
        {
            if (id == current.AccountId)
            {
                return TypedResults.Problem(statusCode: StatusCodes.Status409Conflict, title: "You cannot delete your own account");
            }

            var account = await db.Accounts.FirstOrDefaultAsync(a => a.Id == id, ct);
            if (account is null)
            {
                return TypedResults.NotFound();
            }

            db.Accounts.Remove(account);
            db.Audit(time, current.AccountId, "account.delete", account.UserName);
            await db.SaveChangesAsync(ct);
            return TypedResults.NoContent();
        });

        return api;
    }
}
