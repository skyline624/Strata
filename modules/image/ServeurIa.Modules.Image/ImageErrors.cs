using Grpc.Core;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Image;

/// <summary>A failure the caller can fix or must know about; <see cref="Status"/> is the HTTP status.</summary>
public sealed class ImageException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>Turns the failures of a handler into ProblemDetails.</summary>
public static class ImageErrors
{
    public static TBuilder WithImageErrors<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder =>
        builder.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (ImageException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
            catch (MediaException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
            catch (SchedulerRejectedException ex)
            {
                return Results.Problem(statusCode: 503, title: $"No image engine can run: {ex.Message}");
            }
            catch (EngineStartException ex)
            {
                return Results.Problem(statusCode: 503, title: $"The image engine failed to start: {ex.Message}");
            }
            catch (RpcException ex) when (ex.StatusCode != StatusCode.Cancelled)
            {
                return Results.Problem(statusCode: 502, title: $"The image engine failed: {ex.Status.Detail}");
            }
        });
}
