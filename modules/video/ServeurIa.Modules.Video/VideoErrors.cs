using Grpc.Core;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Video;

/// <summary>A failure the caller can fix or must know about; <see cref="Status"/> is the HTTP status.</summary>
public sealed class VideoException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>Turns the failures of a handler into ProblemDetails.</summary>
public static class VideoErrors
{
    public static TBuilder WithVideoErrors<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder =>
        builder.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (VideoException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
            catch (MediaException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
            catch (Ref2VaException ex)
            {
                return Results.Problem(
                    statusCode: StatusCodes.Status422UnprocessableEntity,
                    title: ex.Message,
                    extensions: new Dictionary<string, object?> { ["code"] = ex.Code, ["details"] = ex.Details });
            }
            catch (SchedulerRejectedException ex)
            {
                return Results.Problem(statusCode: 503, title: $"No video engine can run: {ex.Message}");
            }
            catch (EngineStartException ex)
            {
                return Results.Problem(statusCode: 503, title: $"The video engine failed to start: {ex.Message}");
            }
            catch (RpcException ex) when (ex.StatusCode != StatusCode.Cancelled)
            {
                return Results.Problem(statusCode: 502, title: $"The video engine failed: {ex.Status.Detail}");
            }
        });

    /// <summary>
    /// Reads an upload. Kestrel caps request bodies at 30 MB, so the limit is raised first (the feature is absent or
    /// read-only under TestServer). A body that is not multipart, or is malformed, is a 400.
    /// </summary>
    public static async Task<IFormCollection> ReadFormAsync(HttpRequest request, long maxBytes, CancellationToken ct)
    {
        if (request.HttpContext.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } feature)
        {
            feature.MaxRequestBodySize = maxBytes;
        }

        if (!request.HasFormContentType)
        {
            throw new VideoException(400, "Send the request as multipart/form-data.");
        }

        try
        {
            return await request.ReadFormAsync(ct);
        }
        catch (InvalidDataException ex)
        {
            throw new VideoException(400, $"The multipart body is malformed: {ex.Message}");
        }
    }
}
