using System.Security.Claims;
using Microsoft.AspNetCore.Antiforgery;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record SetupState(bool NeedsAdmin);

public sealed record Credentials(string? UserName, string? Password);

public sealed record AccountDto(Guid Id, string UserName, AccountRole Role, DateTimeOffset CreatedAt, DateTimeOffset? DisabledAt)
{
    public static AccountDto From(Account a) => new(a.Id, a.UserName, a.Role, a.CreatedAt, a.DisabledAt);
}

public sealed record CsrfToken(string HeaderName, string Token);

public sealed record CurrentUser(Guid Id, string UserName, AccountRole Role, string Via, IReadOnlyList<string> Scopes);

public static class AuthEndpoints
{
    public const int MinPasswordLength = 8;

    private static readonly SemaphoreSlim SetupGate = new(1, 1);
    private static readonly string DummyHash = new PasswordHasher<Account>().HashPassword(new Account(), "timing-equalizer");

    public static Dictionary<string, string[]> ValidateCredentials(Credentials request)
    {
        var errors = new Dictionary<string, string[]>();
        if (string.IsNullOrWhiteSpace(request.UserName))
        {
            errors["userName"] = ["userName is required"];
        }

        if (request.Password is null || request.Password.Length < MinPasswordLength)
        {
            errors["password"] = [$"password must have at least {MinPasswordLength} characters"];
        }

        return errors;
    }

    public static RouteGroupBuilder MapSetupEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/setup").WithTags("Setup");

        group.MapGet("/state", async (BrainDbContext db, CancellationToken ct) =>
            new SetupState(NeedsAdmin: !await db.Accounts.AnyAsync(ct)));

        // Only while no account exists: the first admin is created by the install wizard.
        group.MapPost("/admin", async Task<Results<Created<AccountDto>, ValidationProblem, ProblemHttpResult>> (
            Credentials request,
            BrainDbContext db,
            IPasswordHasher<Account> hasher,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var errors = ValidateCredentials(request);
            if (errors.Count > 0)
            {
                return TypedResults.ValidationProblem(errors);
            }

            await SetupGate.WaitAsync(ct);
            try
            {
                if (await db.Accounts.AnyAsync(ct))
                {
                    return TypedResults.Problem(statusCode: StatusCodes.Status409Conflict, title: "Setup already done");
                }

                var account = new Account { UserName = request.UserName!.Trim(), Role = AccountRole.Admin, CreatedAt = time.GetUtcNow() };
                account.PasswordHash = hasher.HashPassword(account, request.Password!);
                db.Accounts.Add(account);
                db.Audit(time, account.Id, "setup.admin", account.UserName);
                await db.SaveChangesAsync(ct);
                return TypedResults.Created($"/api/accounts/{account.Id}", AccountDto.From(account));
            }
            finally
            {
                SetupGate.Release();
            }
        });

        return api;
    }

    public static RouteGroupBuilder MapAuthEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/auth").WithTags("Auth");

        group.MapPost("/login", async Task<IResult> (
            Credentials request,
            HttpContext http,
            BrainDbContext db,
            IPasswordHasher<Account> hasher,
            TimeProvider time,
            CancellationToken ct) =>
        {
            var account = string.IsNullOrWhiteSpace(request.UserName)
                ? null
                : await db.Accounts.FirstOrDefaultAsync(a => a.UserName == request.UserName.Trim(), ct);
            var usable = account is { DisabledAt: null };
            // Same work whether or not the account exists, so response time does not reveal usernames.
            var verdict = hasher.VerifyHashedPassword(account ?? new Account(), usable ? account!.PasswordHash : DummyHash, request.Password ?? "");
            if (!usable || verdict == PasswordVerificationResult.Failed)
            {
                db.Audit(time, account?.Id, "login.failed", request.UserName);
                await db.SaveChangesAsync(ct);
                return TypedResults.Problem(statusCode: StatusCodes.Status401Unauthorized, title: "Invalid user name or password");
            }

            if (verdict == PasswordVerificationResult.SuccessRehashNeeded)
            {
                account!.PasswordHash = hasher.HashPassword(account, request.Password!);
            }

            db.Audit(time, account!.Id, "login");
            await db.SaveChangesAsync(ct);
            await http.SignInAsync(
                AccessExtensions.ConsoleScheme,
                AccessExtensions.CreatePrincipal(account, AccessExtensions.ConsoleScheme),
                new AuthenticationProperties { IsPersistent = true });
            return TypedResults.Ok(AccountDto.From(account));
        });

        // Token for the X-CSRF header; fetch it after login (it is bound to the signed-in user).
        group.MapGet("/csrf", (HttpContext http, IAntiforgery antiforgery) =>
            new CsrfToken(AccessExtensions.CsrfHeader, antiforgery.GetAndStoreTokens(http).RequestToken!));

        group.MapGet("/me", (ClaimsPrincipal user) => new CurrentUser(
                Guid.Parse(user.FindFirstValue(ClaimTypes.NameIdentifier)!),
                user.Identity!.Name!,
                Enum.Parse<AccountRole>(user.FindFirstValue(ClaimTypes.Role)!),
                user.Identity.AuthenticationType!,
                user.FindAll(ScopeHandler.ScopeClaim).Select(c => c.Value).ToList()))
            .RequireAuthorization();

        group.MapPost("/logout", async (HttpContext http) =>
            {
                await http.SignOutAsync(AccessExtensions.ConsoleScheme);
                return TypedResults.NoContent();
            })
            .RequireAuthorization();

        return api;
    }
}
