using Grpc.Core;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Audio;

/// <summary>Turns the failures of a handler into ProblemDetails, or into the OpenAI error envelope for <c>/v1</c> routes.</summary>
public static class AudioErrors
{
    public static TBuilder WithAudioErrors<TBuilder>(this TBuilder builder, bool openAi = false)
        where TBuilder : IEndpointConventionBuilder =>
        builder.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (AudioException ex)
            {
                return Error(ex.Status, ex.Message, openAi);
            }
            catch (SchedulerRejectedException ex)
            {
                return Error(503, $"No audio engine can run: {ex.Message}", openAi);
            }
            catch (EngineStartException ex)
            {
                return Error(503, $"The audio engine failed to start: {ex.Message}", openAi);
            }
            catch (RpcException ex) when (ex.StatusCode != StatusCode.Cancelled)
            {
                return Error(502, $"The audio engine failed: {ex.Status.Detail}", openAi);
            }
        });

    /// <summary>Kestrel caps request bodies at 30 MB; uploads of recordings need more. The feature is absent or read-only under TestServer.</summary>
    public static void AllowBody(HttpRequest request, long bytes)
    {
        if (request.HttpContext.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } feature)
        {
            feature.MaxRequestBodySize = bytes;
        }
    }

    public static IResult Error(int status, string message, bool openAi) =>
        openAi
            ? Results.Json(new { error = new { message, type = status >= 500 ? "server_error" : "invalid_request_error", param = (string?)null, code = (string?)null } }, statusCode: status)
            : Results.Problem(statusCode: status, title: message);
}
