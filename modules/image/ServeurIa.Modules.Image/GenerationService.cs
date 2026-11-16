using System.Text.Json;
using Grpc.Core;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Contracts.Image.V1;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Image.Domain;
using ImageGrpc = ServeurIa.Contracts.Image.V1.Image;

namespace ServeurIa.Modules.Image;

/// <summary>
/// Image generation: validates a request, records it with a Batch task, then in the background leases the engine of the model,
/// streams <c>Image.Generate</c> and imports each PNG into the library as soon as the engine announces it. The lease is held
/// for the call only.
/// </summary>
public sealed class GenerationService(
    IServiceScopeFactory scopes,
    ITaskService tasks,
    IScheduler scheduler,
    ImageModels models,
    IMediaStore media,
    IEnumerable<IMediaUsage> usages,
    TimeProvider time)
{
    private const uint MaxSize = 4096;
    private const uint MaxSteps = 1000;
    private const uint DefaultMaxCount = 8;

    private static readonly string[] Roles = ["", "edit", "subject", "style"];

    /// <summary>Records the request and starts it. Model, sizes and media are checked here, so a bad request is refused before any task exists.</summary>
    public async Task<Generation> StartAsync(Guid accountId, GenerationBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();

        if (string.IsNullOrWhiteSpace(body.Prompt))
        {
            throw new ImageException(400, "The prompt is required.");
        }

        var (route, reportedMax) = await models.ResolveAsync(body.Model, ct);
        var count = body.Count is null or 0 ? 1 : body.Count.Value;
        var maxCount = reportedMax is > 0 ? reportedMax.Value : DefaultMaxCount;
        if (count > maxCount)
        {
            throw new ImageException(400, $"'count' must be between 1 and {maxCount}.");
        }

        var request = new ImageRequest
        {
            Model = route.ModelId,
            Prompt = body.Prompt,
            NegativePrompt = body.NegativePrompt ?? "",
            Width = Limited(body.Width, MaxSize, "width"),
            Height = Limited(body.Height, MaxSize, "height"),
            Steps = Limited(body.Steps, MaxSteps, "steps"),
            Count = count,
        };
        if (body.Strength is { } strength)
        {
            request.Strength = float.IsFinite(strength) && strength is >= 0 and <= 1 ? strength : throw new ImageException(400, "The strength must be between 0 and 1.");
        }

        if (body.Seed is { } seed)
        {
            request.Seed = seed >= 0 ? (ulong)seed : throw new ImageException(400, "The seed must not be negative.");
        }

        if (body.Guidance is { } guidance)
        {
            request.Guidance = float.IsFinite(guidance) ? guidance : throw new ImageException(400, "The guidance must be a number.");
        }

        if (body.References?.Count(r => r.Role == "edit") > 1)
        {
            throw new ImageException(400, "At most one 'edit' reference (the image-to-image source).");
        }

        foreach (var reference in body.References ?? [])
        {
            if (!Roles.Contains(reference.Role ?? ""))
            {
                throw new ImageException(400, $"Unknown reference role '{reference.Role}'. Use one of: edit, subject, style.");
            }

            request.References.Add(new Reference
            {
                Path = media.PathOf(await Media(db, accountId, reference.MediaId, ct)),
                Role = reference.Role ?? "",
            });
        }

        foreach (var (path, weight) in await LoraLookup.ResolveAsync(db, accountId, [.. (body.Loras ?? []).Select(l => (l.LoraId, l.Weight))], ct))
        {
            request.Loras.Add(new LoraWeight { Path = path, Weight = weight });
        }

        var task = await tasks.CreateAsync(accountId, ImageModels.Module, "generation", TaskPriority.Batch, ct);
        var generation = new Generation
        {
            AccountId = accountId,
            EngineId = route.EngineId,
            ModelId = route.ModelId,
            ParamsJson = JsonSerializer.Serialize(body with { Model = route.ModelId, Count = count }, Views.Json),
            State = JobState.Queued,
            TaskId = task.Id,
            CreatedAt = time.GetUtcNow(),
        };
        db.Add(generation);
        await db.SaveChangesAsync(ct);

        // The engine writes its PNG files into a folder of the shared volume; each one is moved to the library.
        var outputDir = media.NewScratchPath("");
        Directory.CreateDirectory(outputDir);
        request.OutputDir = outputDir;
        tasks.Run(task.Id, (progress, token) => RunAsync(generation, request, progress, token));
        return generation;
    }

    /// <summary>
    /// Deletes the record and its images from the library. An unfinished generation is cancelled first, which frees the engine.
    /// An image another generation also holds (same bytes) stays; an image another module uses (a video) refuses with 409.
    /// </summary>
    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var generation = await db.Set<Generation>().OwnedBy(accountId).FirstOrDefaultAsync(g => g.Id == id, ct)
            ?? throw new ImageException(404, "Not found");
        await EnsureNotUsedElsewhereAsync(db, accountId, generation, Views.MediaIds(generation), ct);

        await tasks.CancelAsync(generation.TaskId, ct);
        // Images that arrived while the task was being cancelled.
        await db.Entry(generation).ReloadAsync(ct);
        var ids = Views.MediaIds(generation);
        await EnsureNotUsedElsewhereAsync(db, accountId, generation, ids, ct);
        db.Remove(generation);
        await db.SaveChangesAsync(ct);
        foreach (var mediaId in ids)
        {
            if (!await HeldByOtherAsync(db, accountId, id, mediaId, ct))
            {
                await media.DeleteAsync(accountId, mediaId, ct);
            }
        }
    }

    /// <summary>Removes one image; the record goes too when it was the last one of a generation that is not running.</summary>
    public async Task DeleteImageAsync(Guid accountId, Guid id, Guid mediaId, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var generation = await db.Set<Generation>().OwnedBy(accountId).FirstOrDefaultAsync(g => g.Id == id, ct)
            ?? throw new ImageException(404, "Not found");
        var ids = Views.MediaIds(generation);
        if (!ids.Remove(mediaId))
        {
            throw new ImageException(404, "Not found");
        }

        await EnsureNotUsedElsewhereAsync(db, accountId, generation, [mediaId], ct);
        generation.MediaIdsJson = JsonSerializer.Serialize(ids);
        if (ids.Count == 0 && generation.State is not (JobState.Queued or JobState.Running))
        {
            db.Remove(generation);
        }

        await db.SaveChangesAsync(ct);
        if (!await HeldByOtherAsync(db, accountId, id, mediaId, ct))
        {
            await media.DeleteAsync(accountId, mediaId, ct);
        }
    }

    private async Task EnsureNotUsedElsewhereAsync(BrainDbContext db, Guid accountId, Generation generation, IEnumerable<Guid> ids, CancellationToken ct)
    {
        foreach (var mediaId in ids)
        {
            if (await HeldByOtherAsync(db, accountId, generation.Id, mediaId, ct))
            {
                continue;
            }

            foreach (var usage in usages.Where(u => u is not ImageModule.ImageMediaUsage))
            {
                if (await usage.IsUsedAsync(accountId, mediaId, ct))
                {
                    throw new ImageException(409, "An image of this generation is used by a video. Delete that first.");
                }
            }
        }
    }

    /// <summary>The same bytes can belong to two generations (one library row per account and content).</summary>
    private static async Task<bool> HeldByOtherAsync(BrainDbContext db, Guid accountId, Guid generationId, Guid mediaId, CancellationToken ct)
    {
        var key = mediaId.ToString();
        return await db.Set<Generation>().OwnedBy(accountId).AnyAsync(g => g.Id != generationId && g.MediaIdsJson.Contains(key), ct);
    }

    private static uint Limited(uint? value, uint max, string name) =>
        value is null ? 0 : value <= max ? value.Value : throw new ImageException(400, $"'{name}' must be at most {max}.");

    private static async Task<MediaAsset> Media(BrainDbContext db, Guid accountId, Guid id, CancellationToken ct)
    {
        var row = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == id, ct)
            ?? throw new ImageException(404, $"Media {id} not found.");
        return row.Kind == MediaKind.Image
            ? row
            : throw new ImageException(400, $"Media {id} is {row.Kind.ToString().ToLowerInvariant()}, expected image.");
    }

    private async Task<string?> RunAsync(Generation generation, ImageRequest request, ITaskProgress progress, CancellationToken ct)
    {
        var shortId = generation.Id.ToString("N")[..8];
        var imported = new HashSet<string>();
        try
        {
            await Update(generation.Id, g => g.State = JobState.Running);
            await progress.ReportAsync(0, 100, "queued");
            ImageResult? result = null;
            await using (var lease = await scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), ImageModels.Module, generation.EngineId, generation.ModelId, WorkPriority.Batch, generation.AccountId), ct))
            {
                using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
                using var call = new ImageGrpc.ImageClient(channel).Generate(request, cancellationToken: ct);
                await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
                {
                    switch (ev.EventCase)
                    {
                        case ImageEvent.EventOneofCase.Progress:
                            var (done, stage) = GenerationStages.Map(ev.Progress.Done, ev.Progress.Total, ev.Progress.Stage);
                            await progress.ReportAsync(done, 100, stage);
                            break;
                        case ImageEvent.EventOneofCase.Image:
                            await ImportAsync(generation, ev.Image, imported, shortId, ct);
                            break;
                        case ImageEvent.EventOneofCase.Result:
                            result = ev.Result;
                            break;
                    }
                }
            }

            // An engine that only reports its images at the end.
            foreach (var image in result?.Images ?? [])
            {
                await ImportAsync(generation, image, imported, shortId, ct);
            }

            if (result is null || imported.Count == 0)
            {
                throw new InvalidOperationException("The engine finished without writing an image.");
            }

            await progress.ReportAsync(99, 100, "import");
            var current = await Update(generation.Id, _ => { });
            var json = JsonSerializer.Serialize(
                new { generationId = generation.Id, mediaIds = current is null ? [] : Views.MediaIds(current), seed = current?.Seed, metricsJson = result.MetricsJson },
                Views.Json);
            await progress.ReportAsync(100, 100, "done");
            // The task ends first: a finished generation always has a finished task.
            await tasks.CompleteAsync(generation.TaskId, json, CancellationToken.None);
            await Update(generation.Id, g => g.State = JobState.Succeeded);
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await Update(generation.Id, g => g.State = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            var message = ex is RpcException rpc ? rpc.Status.Detail : ex.Message;
            await tasks.FailAsync(generation.TaskId, message, CancellationToken.None);
            await Update(generation.Id, g =>
            {
                g.State = JobState.Failed;
                g.Error = message;
            });
            throw;
        }
        finally
        {
            try
            {
                Directory.Delete(request.OutputDir, recursive: true);
            }
            catch (IOException)
            {
                // Best effort: a leftover scratch folder is harmless.
            }
        }
    }

    /// <summary>One finished image: into the library, then onto the generation, so a poll sees it at once.</summary>
    private async Task ImportAsync(Generation generation, GeneratedImage image, HashSet<string> imported, string shortId, CancellationToken ct)
    {
        if (!imported.Add(image.Path))
        {
            return;
        }

        var stored = await media.ImportFileAsync(generation.AccountId, image.Path, $"image-{shortId}-{imported.Count:00}.png", ct);
        var kept = await Update(generation.Id, g =>
        {
            var ids = Views.MediaIds(g);
            if (!ids.Contains(stored.Id))
            {
                ids.Add(stored.Id);
                g.MediaIdsJson = JsonSerializer.Serialize(ids);
            }

            g.Seed ??= unchecked((long)image.Seed);
        });
        if (kept is null)
        {
            // The generation was deleted while the image was on its way.
            await media.DeleteAsync(generation.AccountId, stored.Id, CancellationToken.None);
        }
    }

    /// <summary>Applies a change to the record; null when it no longer exists.</summary>
    private async Task<Generation?> Update(Guid id, Action<Generation> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Generation>().IgnoreQueryFilters().FirstOrDefaultAsync(g => g.Id == id) is not { } generation)
        {
            return null;
        }

        change(generation);
        if (generation.State is JobState.Succeeded or JobState.Failed or JobState.Cancelled)
        {
            generation.EndedAt = time.GetUtcNow();
        }

        await db.SaveChangesAsync();
        return generation;
    }
}
