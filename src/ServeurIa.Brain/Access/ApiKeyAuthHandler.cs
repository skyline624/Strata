using System.Net.Http.Headers;
using System.Text.Encodings.Web;
using Microsoft.AspNetCore.Authentication;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Access;

/// <summary>Reads <c>Authorization: Bearer sia_...</c> or <c>x-api-key</c>; only the SHA-256 of keys is stored.</summary>
public sealed class ApiKeyAuthHandler(
    IOptionsMonitor<AuthenticationSchemeOptions> options,
    ILoggerFactory logger,
    UrlEncoder encoder,
    TimeProvider time)
    : AuthenticationHandler<AuthenticationSchemeOptions>(options, logger, encoder)
{
    private static readonly TimeSpan LastUsedGranularity = TimeSpan.FromMinutes(1);

    protected override async Task<AuthenticateResult> HandleAuthenticateAsync()
    {
        var secret = ReadSecret();
        if (secret is null)
        {
            return AuthenticateResult.NoResult();
        }

        var db = Context.RequestServices.GetRequiredService<BrainDbContext>();
        var prefix = ApiKeySecret.Prefix(secret);
        var candidates = await db.ApiKeys.Where(k => k.Prefix == prefix && k.RevokedAt == null).ToListAsync(Context.RequestAborted);
        var key = candidates.FirstOrDefault(k => ApiKeySecret.Matches(secret, k.Hash));
        if (key is null)
        {
            return AuthenticateResult.Fail("invalid API key");
        }

        var account = await db.Accounts.FirstOrDefaultAsync(a => a.Id == key.AccountId, Context.RequestAborted);
        if (account is null || account.DisabledAt is not null)
        {
            return AuthenticateResult.Fail("account disabled");
        }

        var now = time.GetUtcNow();
        if (key.LastUsedAt is null || now - key.LastUsedAt > LastUsedGranularity)
        {
            key.LastUsedAt = now;
            await db.SaveChangesAsync(Context.RequestAborted);
        }

        var principal = AccessExtensions.CreatePrincipal(account, Scheme.Name, key.Scopes);
        return AuthenticateResult.Success(new AuthenticationTicket(principal, Scheme.Name));
    }

    protected override Task HandleChallengeAsync(AuthenticationProperties properties)
    {
        Response.StatusCode = StatusCodes.Status401Unauthorized;
        Response.Headers.WWWAuthenticate = "Bearer";
        return Task.CompletedTask;
    }

    private string? ReadSecret()
    {
        if (Request.Headers.TryGetValue("x-api-key", out var header) && !string.IsNullOrWhiteSpace(header))
        {
            return header.ToString().Trim();
        }

        return AuthenticationHeaderValue.TryParse(Request.Headers.Authorization, out var auth)
            && auth.Scheme.Equals("Bearer", StringComparison.OrdinalIgnoreCase)
            && !string.IsNullOrWhiteSpace(auth.Parameter)
                ? auth.Parameter.Trim()
                : null;
    }
}
