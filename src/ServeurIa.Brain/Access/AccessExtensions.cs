using System.Security.Claims;
using Microsoft.AspNetCore.Antiforgery;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Authentication.Cookies;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection.Extensions;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Access;

public static class AccessExtensions
{
    public const string ConsoleScheme = "console";
    public const string ApiKeyScheme = "apikey";
    public const string CsrfHeader = "X-CSRF";

    private const string AutoScheme = "auto";
    private const string ConsolePolicy = "console";
    private const string ConsoleOrAdminPolicy = "console-or-admin";
    private const string MediaPolicy = "media";

    /// <summary>Console cookie + API keys, scope policies, CSRF, and <see cref="ICurrentAccount"/>.</summary>
    public static IServiceCollection AddAccess(this IServiceCollection services)
    {
        services.AddPersistence();
        services.AddHttpContextAccessor();
        services.AddScoped<ICurrentAccount, HttpCurrentAccount>();
        services.TryAddSingleton<IPasswordHasher<Account>, PasswordHasher<Account>>();

        services.AddAuthentication(AutoScheme)
            .AddPolicyScheme(AutoScheme, null, o => o.ForwardDefaultSelector = ctx =>
                ctx.Request.Headers.ContainsKey("x-api-key") || ctx.Request.Headers.Authorization.ToString().StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase)
                    ? ApiKeyScheme
                    : ConsoleScheme)
            .AddCookie(ConsoleScheme, o =>
            {
                o.Cookie.Name = "sia.console";
                o.Cookie.HttpOnly = true;
                o.Cookie.SecurePolicy = CookieSecurePolicy.SameAsRequest;
                o.Cookie.SameSite = SameSiteMode.Strict;
                o.ExpireTimeSpan = TimeSpan.FromDays(7);
                o.SlidingExpiration = true;
                o.Events.OnRedirectToLogin = ctx =>
                {
                    ctx.Response.StatusCode = StatusCodes.Status401Unauthorized;
                    return Task.CompletedTask;
                };
                o.Events.OnRedirectToAccessDenied = ctx =>
                {
                    ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
                    return Task.CompletedTask;
                };
                o.Events.OnValidatePrincipal = RefreshFromDatabaseAsync;
            })
            .AddScheme<AuthenticationSchemeOptions, ApiKeyAuthHandler>(ApiKeyScheme, null);

        services.AddSingleton<IAuthorizationHandler, ScopeHandler>();
        services.AddAuthorization(o =>
        {
            foreach (var scope in Scopes.All)
            {
                o.AddPolicy(ScopePolicy(scope), p => p.AddRequirements(new ScopeRequirement(scope)));
            }

            o.AddPolicy(ConsolePolicy, p => p.RequireAssertion(c => c.User.Identity?.AuthenticationType == ConsoleScheme));
            // The shared library serves the Video, Image, Music and 3D modules: console users, and keys of one of these scopes.
            o.AddPolicy(MediaPolicy, p => p.RequireAuthenticatedUser().RequireAssertion(c =>
                c.User.Identity?.AuthenticationType != ApiKeyScheme
                || c.User.HasClaim(ScopeHandler.ScopeClaim, Scopes.Video)
                || c.User.HasClaim(ScopeHandler.ScopeClaim, Scopes.Image)
                || c.User.HasClaim(ScopeHandler.ScopeClaim, Scopes.Music)
                || c.User.HasClaim(ScopeHandler.ScopeClaim, Scopes.Model3d)));
            o.AddPolicy(ConsoleOrAdminPolicy, p => p.RequireAuthenticatedUser().RequireAssertion(c =>
                c.User.Identity?.AuthenticationType == ConsoleScheme || ScopeHandler.IsAdminKey(c.User)));
        });

        services.AddAntiforgery(o =>
        {
            o.HeaderName = CsrfHeader;
            o.Cookie.Name = "sia.csrf";
            o.Cookie.SameSite = SameSiteMode.Strict;
            o.Cookie.SecurePolicy = CookieSecurePolicy.SameAsRequest;
        });
        return services;
    }

    public static string ScopePolicy(string scope) => Scopes.Policy(scope);

    /// <summary>Console users pass every non-admin scope; API keys need the scope; <c>admin</c> needs an admin account.</summary>
    public static TBuilder RequireScope<TBuilder>(this TBuilder builder, string scope)
        where TBuilder : IEndpointConventionBuilder => builder.RequireAuthorization(ScopePolicy(scope));

    /// <summary>The media library: any console user, or a key with the <c>video</c>, <c>image</c>, <c>music</c> or <c>3d</c> scope.</summary>
    public static TBuilder RequireMediaAccess<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder => builder.RequireAuthorization(MediaPolicy);

    /// <summary>Console cookie only (an API key cannot manage keys).</summary>
    public static TBuilder RequireConsole<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder => builder.RequireAuthorization(ConsolePolicy);

    /// <summary>Read-only admin data: any signed-in console user, or an <c>admin</c> key of an admin account.</summary>
    public static TBuilder RequireConsoleOrAdmin<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder => builder.RequireAuthorization(ConsoleOrAdminPolicy);

    public static ClaimsPrincipal CreatePrincipal(Account account, string scheme, IEnumerable<string>? scopes = null)
    {
        var claims = new List<Claim>
        {
            new(ClaimTypes.NameIdentifier, account.Id.ToString()),
            new(ClaimTypes.Name, account.UserName),
            new(ClaimTypes.Role, account.Role.ToString()),
        };
        claims.AddRange((scopes ?? []).Select(s => new Claim(ScopeHandler.ScopeClaim, s)));
        return new ClaimsPrincipal(new ClaimsIdentity(claims, scheme));
    }

    /// <summary>Applies pipeline pieces in the right order; call before mapping endpoints.</summary>
    public static IApplicationBuilder UseAccess(this IApplicationBuilder app)
    {
        app.UseAuthentication();
        app.UseMiddleware<CsrfMiddleware>();
        app.UseAuthorization();
        return app;
    }

    // A disabled or deleted account loses its session immediately; role changes apply without a new login.
    private static async Task RefreshFromDatabaseAsync(CookieValidatePrincipalContext ctx)
    {
        var id = ctx.Principal?.FindFirstValue(ClaimTypes.NameIdentifier);
        var db = ctx.HttpContext.RequestServices.GetRequiredService<BrainDbContext>();
        var account = Guid.TryParse(id, out var guid) ? await db.Accounts.AsNoTracking().FirstOrDefaultAsync(a => a.Id == guid) : null;
        if (account is null || account.DisabledAt is not null)
        {
            ctx.RejectPrincipal();
            await ctx.HttpContext.SignOutAsync(ConsoleScheme);
            return;
        }

        ctx.ReplacePrincipal(CreatePrincipal(account, ConsoleScheme));
    }
}

public sealed class HttpCurrentAccount(IHttpContextAccessor accessor) : ICurrentAccount
{
    public Guid? AccountId =>
        Guid.TryParse(accessor.HttpContext?.User.FindFirstValue(ClaimTypes.NameIdentifier), out var id) ? id : null;

    public AccountRole? Role =>
        Enum.TryParse<AccountRole>(accessor.HttpContext?.User.FindFirstValue(ClaimTypes.Role), out var role) ? role : null;
}
