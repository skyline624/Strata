using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Core.Modules;

namespace ServeurIa.Modules.Model3d;

/// <summary>
/// 3D: a model from one image (plus optional side views) with TRELLIS.2 or Pixal3D, or an existing mesh textured from an image with TRELLIS.2. Files
/// live in the shared media library (<c>/api/media</c>); the work runs on the GPU through the scheduler.
/// </summary>
public sealed class Model3dModule : IBrainModule
{
    public const string ModuleId = Model3dService.Module;

    public string Id => ModuleId;

    public void AddServices(IServiceCollection services, IConfiguration configuration) =>
        services.AddSingleton<Model3dService>();

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var group = endpoints.MapGroup("/api/3d")
            .WithTags("Model3d")
            .RequireAuthorization(Scopes.Policy(Scopes.Model3d))
            .WithModel3dErrors();
        group.MapGet("/options", (Model3dService models) => Model3dRules.Options(models.IsAvailable));
        group.MapPost("/models", async (Model3dRequest body, ICurrentAccount current, Model3dService models, CancellationToken ct) =>
        {
            var taskId = await models.StartAsync(current.AccountId!.Value, body, ct);
            return Results.Accepted($"/api/tasks/{taskId}", new { taskId });
        });
    }
}
