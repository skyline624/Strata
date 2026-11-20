using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Media;

namespace ServeurIa.Modules.Model3d;

/// <summary>A failure the caller can fix; <see cref="Status"/> is the HTTP status.</summary>
public sealed class Model3dException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

public static class Model3dErrors
{
    public static TBuilder WithModel3dErrors<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder =>
        builder.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (Model3dException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
            catch (MediaException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
        });
}
