using System.Text.Json;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Net.Http.Headers;

namespace ServeurIa.Modules.Llm.LibreTranslate;

/// <summary>
/// SillyTavern sends the key as <c>api_key</c> in the body (or the query), never as a header. This middleware, which runs before
/// authentication, copies it into <c>Authorization: Bearer</c> on the LibreTranslate routes when the request carries no credentials
/// itself: the usual key check (scope <c>llm</c>) then applies unchanged. Anything unreadable is left alone and the request fails as anonymous.
/// </summary>
public sealed class LibreTranslateKeyMiddleware(RequestDelegate next)
{
    // The text limit is 20 000 characters: a bigger body is not a translation request. Past this the peek fails and the request stays anonymous.
    private const int MaxPeekBytes = 1024 * 1024;

    public async Task InvokeAsync(HttpContext context)
    {
        var request = context.Request;
        if (LibreTranslateEndpoints.IsLibrePath(request.Path)
            && !request.Headers.ContainsKey("x-api-key")
            && !request.Headers.ContainsKey(HeaderNames.Authorization)
            && await ReadKeyAsync(request) is { Length: > 0 } key)
        {
            request.Headers.Authorization = "Bearer " + key;
        }

        await next(context);
    }

    private static async Task<string?> ReadKeyAsync(HttpRequest request)
    {
        if (request.Query["api_key"].ToString() is { Length: > 0 } fromQuery)
        {
            return fromQuery.Trim();
        }

        if (!HttpMethods.IsPost(request.Method) || request.ContentLength == 0)
        {
            return null;
        }

        try
        {
            if (request.HasFormContentType)
            {
                return (await request.ReadFormAsync(request.HttpContext.RequestAborted))["api_key"].ToString().Trim();
            }

            // The endpoint reads the body again: buffer it, and rewind.
            request.EnableBuffering(bufferThreshold: 64 * 1024, bufferLimit: MaxPeekBytes);
            using var document = await JsonDocument.ParseAsync(request.Body, cancellationToken: request.HttpContext.RequestAborted);
            return document.RootElement.ValueKind == JsonValueKind.Object
                && document.RootElement.TryGetProperty("api_key", out var key)
                && key.ValueKind == JsonValueKind.String
                    ? key.GetString()?.Trim()
                    : null;
        }
        catch (Exception e) when (e is JsonException or InvalidDataException or IOException or InvalidOperationException)
        {
            return null;
        }
        finally
        {
            if (request.Body.CanSeek)
            {
                request.Body.Position = 0;
            }
        }
    }
}

/// <summary>Puts <see cref="LibreTranslateKeyMiddleware"/> first in the pipeline, before authentication (a module cannot reach the pipeline otherwise).</summary>
internal sealed class LibreTranslateKeyStartupFilter : IStartupFilter
{
    public Action<IApplicationBuilder> Configure(Action<IApplicationBuilder> next) => app =>
    {
        app.UseMiddleware<LibreTranslateKeyMiddleware>();
        next(app);
    };
}
