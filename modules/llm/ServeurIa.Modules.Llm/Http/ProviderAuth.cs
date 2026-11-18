using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Authorization.Policy;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>
/// A refused <c>/v1/*</c> call gets the error envelope of the provider (Anthropic on <c>/v1/messages</c>, OpenAI elsewhere)
/// instead of an empty 401/403, so the official SDKs raise their usual errors; the LibreTranslate routes answer <c>{"error":"..."}</c>.
/// Every other route keeps the default behaviour.
/// </summary>
public sealed class ProviderAuthResultHandler : IAuthorizationMiddlewareResultHandler
{
    private readonly AuthorizationMiddlewareResultHandler _default = new();

    public Task HandleAsync(RequestDelegate next, HttpContext context, AuthorizationPolicy policy, PolicyAuthorizationResult authorizeResult)
    {
        var libre = LibreTranslate.LibreTranslateEndpoints.IsLibrePath(context.Request.Path);
        if (authorizeResult.Succeeded || !(libre || context.Request.Path.StartsWithSegments("/v1")))
        {
            return _default.HandleAsync(next, context, policy, authorizeResult);
        }

        var provider = libre ? Provider.LibreTranslate : context.Request.Path.StartsWithSegments("/v1/messages") ? Provider.Anthropic : Provider.OpenAi;
        var error = authorizeResult.Challenged
            ? new LlmApiException(StatusCodes.Status401Unauthorized, "Missing or invalid API key.", "invalid_api_key")
            : new LlmApiException(StatusCodes.Status403Forbidden, "This API key is not allowed to use this endpoint.", "insufficient_scope");
        if (authorizeResult.Challenged)
        {
            context.Response.Headers.WWWAuthenticate = "Bearer";
        }

        return ProviderErrors.WriteAsync(context.Response, provider, error, context.RequestAborted);
    }
}
