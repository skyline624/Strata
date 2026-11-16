using Microsoft.AspNetCore.Http.HttpResults;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Models;

namespace ServeurIa.Brain.Endpoints;

public sealed record ImportModelRequest(string? EngineId, string? ModelId, Dictionary<string, string>? FileMap);

public sealed record TaskStarted(Guid TaskId);

public static class ModelEndpoints
{
    public static RouteGroupBuilder MapModelEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/models").WithTags("Models").RequireScope(Scopes.Admin);
        group.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (ModelException e)
            {
                return Results.Problem(statusCode: e.Status, title: e.Message);
            }
        });

        group.MapGet("/", (IModelStore models, CancellationToken ct) => models.ListAsync(ct));

        group.MapPost("/{engineId}/{modelId}/accept-license", (string engineId, string modelId, IModelStore models, ICurrentAccount current, CancellationToken ct) =>
            models.AcceptLicenseAsync(engineId, modelId, current.AccountId!.Value, ct));

        group.MapPost("/{engineId}/{modelId}/download", async (string engineId, string modelId, IModelStore models, ICurrentAccount current, CancellationToken ct) =>
        {
            var taskId = await models.StartDownloadAsync(engineId, modelId, current.AccountId!.Value, ct);
            return TypedResults.Accepted($"/api/tasks/{taskId}", new TaskStarted(taskId));
        });

        group.MapPost("/import", async Task<Results<Accepted<TaskStarted>, ValidationProblem>> (ImportModelRequest request, IModelStore models, ICurrentAccount current, CancellationToken ct) =>
        {
            if (string.IsNullOrWhiteSpace(request.EngineId) || string.IsNullOrWhiteSpace(request.ModelId) || request.FileMap is not { Count: > 0 })
            {
                return TypedResults.ValidationProblem(new Dictionary<string, string[]> { ["request"] = ["engineId, modelId and a non-empty fileMap are required"] });
            }

            var taskId = await models.ImportAsync(request.EngineId, request.ModelId, request.FileMap, current.AccountId!.Value, ct);
            return TypedResults.Accepted($"/api/tasks/{taskId}", new TaskStarted(taskId));
        });

        return api;
    }
}
