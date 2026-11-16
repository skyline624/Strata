using System.Text.Json;
using Microsoft.AspNetCore.Http.Features;

namespace ServeurIa.Modules.Llm.Http;

/// <summary>What every public endpoint shares: bounded JSON input, and every failure answered in the caller's provider format.</summary>
internal static class ApiPipeline
{
    // Images travel inline as base64: room for a few of the 20 MB the loader accepts.
    private const long MaxBodyBytes = 128L * 1024 * 1024;

    private static readonly JsonSerializerOptions ReadOptions = new(JsonSerializerDefaults.Web)
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
    };

    public static async Task<T> ReadAsync<T>(HttpContext context)
        where T : class
    {
        if (context.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = MaxBodyBytes;
        }

        try
        {
            return await JsonSerializer.DeserializeAsync<T>(context.Request.Body, ReadOptions, context.RequestAborted)
                ?? throw LlmApiException.BadRequest("The request body must be a JSON object.");
        }
        catch (JsonException e)
        {
            throw LlmApiException.BadRequest($"Invalid JSON: {e.Message}");
        }
    }

    /// <summary>Runs an endpoint. A caller that left is not an error; any other failure becomes the provider's error body.</summary>
    public static async Task RunAsync(HttpContext context, Provider provider, Func<CancellationToken, Task> action)
    {
        try
        {
            await action(context.RequestAborted);
        }
        catch (Exception e) when (e is OperationCanceledException && context.RequestAborted.IsCancellationRequested)
        {
            // The caller disconnected: nothing to answer.
        }
        catch (Exception e)
        {
            var error = LlmApiException.From(e);
            if (e is not LlmApiException)
            {
                context.RequestServices.GetRequiredService<ILoggerFactory>().CreateLogger("ServeurIa.Modules.Llm").LogWarning(e, "LLM request failed");
            }

            if (!context.Response.HasStarted)
            {
                await ProviderErrors.WriteAsync(context.Response, provider, error);
            }
        }
    }

    /// <summary>The stream already started, so the status cannot change: the error travels as an event.</summary>
    public static async Task StreamErrorAsync(HttpContext context, SseWriter sse, Provider provider, Exception e)
    {
        var error = LlmApiException.From(e);
        if (e is not LlmApiException)
        {
            context.RequestServices.GetRequiredService<ILoggerFactory>().CreateLogger("ServeurIa.Modules.Llm").LogWarning(e, "LLM stream failed");
        }

        await sse.SendAsync(ProviderErrors.Body(provider, error), provider == Provider.Anthropic ? "error" : null, CancellationToken.None);
    }
}
