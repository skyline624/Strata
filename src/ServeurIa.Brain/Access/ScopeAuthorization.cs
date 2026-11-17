using System.Security.Claims;
using Microsoft.AspNetCore.Antiforgery;
using Microsoft.AspNetCore.Authorization;
using ServeurIa.Core.Access;

namespace ServeurIa.Brain.Access;

public sealed class ScopeRequirement(string scope) : IAuthorizationRequirement
{
    public string Scope { get; } = scope;
}

public sealed class ScopeHandler : AuthorizationHandler<ScopeRequirement>
{
    public const string ScopeClaim = "scope";

    public static bool IsAdminKey(ClaimsPrincipal user) =>
        user.FindFirstValue(ClaimTypes.Role) == nameof(AccountRole.Admin) && user.HasClaim(ScopeClaim, Scopes.Admin);

    protected override Task HandleRequirementAsync(AuthorizationHandlerContext context, ScopeRequirement requirement)
    {
        var user = context.User;
        if (user.Identity is not { IsAuthenticated: true })
        {
            return Task.CompletedTask;
        }

        var isKey = user.Identity.AuthenticationType == AccessExtensions.ApiKeyScheme;
        var isAdmin = user.FindFirstValue(ClaimTypes.Role) == nameof(AccountRole.Admin);
        var hasScope = user.HasClaim(ScopeClaim, requirement.Scope);

        var allowed = requirement.Scope switch
        {
            Scopes.Admin => isAdmin && (!isKey || hasScope),
            // OSINT is never implicit: a console user needs the admin role (there is no per-user grant), a key needs the scope.
            Scopes.Osint => isKey ? hasScope : isAdmin,
            _ => !isKey || hasScope,
        };
        if (allowed)
        {
            context.Succeed(requirement);
        }

        return Task.CompletedTask;
    }
}

/// <summary>A cookie-authenticated unsafe request must carry the <c>X-CSRF</c> token from <c>GET /api/auth/csrf</c>.</summary>
public sealed class CsrfMiddleware(RequestDelegate next)
{
    public async Task InvokeAsync(HttpContext context, IAntiforgery antiforgery)
    {
        var unsafeMethod = !(HttpMethods.IsGet(context.Request.Method) || HttpMethods.IsHead(context.Request.Method)
            || HttpMethods.IsOptions(context.Request.Method) || HttpMethods.IsTrace(context.Request.Method));
        if (unsafeMethod && context.User.Identity?.AuthenticationType == AccessExtensions.ConsoleScheme)
        {
            try
            {
                await antiforgery.ValidateRequestAsync(context);
            }
            catch (AntiforgeryValidationException)
            {
                await Results.Problem(statusCode: StatusCodes.Status403Forbidden, title: "Missing or invalid CSRF token").ExecuteAsync(context);
                return;
            }
        }

        await next(context);
    }
}
