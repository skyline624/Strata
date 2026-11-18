using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace ServeurIa.Modules.Osint;

/// <summary>A failure the caller can fix or must know about; <see cref="Status"/> is the HTTP status.</summary>
public sealed class OsintException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

public static class OsintErrors
{
    public static TBuilder WithOsintErrors<TBuilder>(this TBuilder builder)
        where TBuilder : IEndpointConventionBuilder =>
        builder.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (OsintException ex)
            {
                return Results.Problem(statusCode: ex.Status, title: ex.Message);
            }
        });
}
