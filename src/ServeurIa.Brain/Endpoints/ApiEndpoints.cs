using System.Text.Json.Serialization;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Media;

namespace ServeurIa.Brain.Endpoints;

public static class ApiEndpoints
{
    public static IServiceCollection AddBrainApi(this IServiceCollection services)
    {
        services.AddProblemDetails();
        services.AddOpenApi();
        // The media library takes uploads of up to 2 GiB.
        services.Configure<Microsoft.AspNetCore.Http.Features.FormOptions>(o => o.MultipartBodyLengthLimit = Math.Max(o.MultipartBodyLengthLimit, IMediaStore.MaxUploadBytes));
        services.ConfigureHttpJsonOptions(o => o.SerializerOptions.Converters.Add(new JsonStringEnumConverter()));
        return services;
    }

    /// <summary>Errors as ProblemDetails, then the access pipeline (authentication, CSRF, authorization).</summary>
    public static IApplicationBuilder UseBrainPipeline(this IApplicationBuilder app)
    {
        app.UseExceptionHandler();
        app.UseStatusCodePages();
        app.UseAccess();
        return app;
    }

    /// <summary>
    /// Maps the core admin API under <c>/api</c>, one group per area. Each group sets its own access rule
    /// (<c>RequireScope</c>, <c>RequireConsole</c>, or plain <c>RequireAuthorization</c>).
    /// </summary>
    public static IEndpointRouteBuilder MapBrainApi(this IEndpointRouteBuilder app)
    {
        app.MapOpenApi();
        var api = app.MapGroup("/api");
        api.MapSetupEndpoints();
        api.MapAuthEndpoints();
        api.MapAccountEndpoints();
        api.MapKeyEndpoints();
        api.MapModelEndpoints();
        api.MapTaskEndpoints();
        api.MapMediaEndpoints();
        api.MapDraftEndpoints();
        api.MapLoraEndpoints();
        return app;
    }
}
