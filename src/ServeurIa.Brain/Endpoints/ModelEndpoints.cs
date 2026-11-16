using System.Runtime.CompilerServices;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.Extensions.Options;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;

namespace ServeurIa.Brain.Endpoints;

public sealed record ImportModelRequest(string? EngineId, string? ModelId, Dictionary<string, string>? FileMap, string[]? Alternatives = null);

public sealed record TaskStarted(Guid TaskId);

public static class ModelEndpoints
{
    private static readonly TimeSpan WatchInterval = TimeSpan.FromMilliseconds(500);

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

        group.MapGet("/", async (IModelStore models, IEngineCatalog catalog, IOptions<BrainOptions> options, CancellationToken ct) =>
        {
            var items = (await models.ListAsync(ct)).Select(m => ModelView.From(m, ModuleOf(catalog, m.EngineId))).ToList();
            return new ModelsView(items, Disk(options.Value.ModelsDir!, items));
        });

        group.MapPost("/{engineId}/{modelId}/accept-license", async (string engineId, string modelId, IModelStore models, IEngineCatalog catalog, ICurrentAccount current, CancellationToken ct) =>
            ModelView.From(await models.AcceptLicenseAsync(engineId, modelId, current.AccountId!.Value, ct), ModuleOf(catalog, engineId)));

        // The state of one model while it downloads or verifies: a message per change, ends when it settles.
        group.MapGet("/{engineId}/{modelId}/events", async Task<IResult> (string engineId, string modelId, IModelStore models, IEngineCatalog catalog, CancellationToken ct) =>
            (await models.ListAsync(ct)).Any(m => m.EngineId == engineId && m.ModelId == modelId)
                ? TypedResults.ServerSentEvents(Watch(models, ModuleOf(catalog, engineId), engineId, modelId, ct))
                : TypedResults.NotFound());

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

            var taskId = await models.ImportAsync(request.EngineId, request.ModelId, request.FileMap, request.Alternatives, current.AccountId!.Value, ct);
            return TypedResults.Accepted($"/api/tasks/{taskId}", new TaskStarted(taskId));
        });

        return api;
    }

    private static string ModuleOf(IEngineCatalog catalog, string engineId) => catalog.Find(engineId)?.Module ?? "";

    private static async IAsyncEnumerable<ModelView> Watch(IModelStore models, string module, string engineId, string modelId, [EnumeratorCancellation] CancellationToken ct)
    {
        (ModelViewState, long, string?)? last = null;
        while (true)
        {
            var status = (await models.ListAsync(ct)).FirstOrDefault(m => m.EngineId == engineId && m.ModelId == modelId);
            if (status is null)
            {
                yield break;
            }

            var view = ModelView.From(status, module);
            if (view.Progress != last)
            {
                yield return view;
                last = view.Progress;
            }

            if (!ModelView.IsBusy(view.State))
            {
                yield break;
            }

            await Task.Delay(WatchInterval, ct);
        }
    }

    /// <summary>Space taken by ready models, and what the drive holding the models folder has left.</summary>
    private static DiskView Disk(string modelsDir, IEnumerable<ModelView> items)
    {
        var used = items.Where(m => m.State == ModelViewState.Ready).Sum(m => m.Bytes);
        try
        {
            var full = Path.GetFullPath(modelsDir);
            var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
            var drive = DriveInfo.GetDrives()
                .Where(d => d.IsReady && full.StartsWith(d.RootDirectory.FullName, comparison))
                .MaxBy(d => d.RootDirectory.FullName.Length);
            return new DiskView(full, used, drive?.AvailableFreeSpace ?? 0, drive?.TotalSize ?? 0);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return new DiskView(modelsDir, used, 0, 0);
        }
    }
}
