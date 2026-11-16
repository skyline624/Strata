using System.Text.Json;
using Grpc.Core;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Contracts.Video.V1;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;
using VideoGrpc = ServeurIa.Contracts.Video.V1.Video;

namespace ServeurIa.Modules.Video;

/// <summary>
/// Sequence generation: validates a request, records it with a Batch task, then in the background leases the engine of the
/// model, streams <c>Video.Generate</c>, and hashes the output file into the library. The lease is held for the call only.
/// </summary>
public sealed class SequenceService(
    IServiceScopeFactory scopes,
    ITaskService tasks,
    IScheduler scheduler,
    VideoModels models,
    IMediaStore media,
    TimeProvider time)
{
    private const uint MaxSize = 4096;
    private const uint MaxFrames = 2000;
    private const uint MaxSteps = 1000;

    private static readonly string[] Roles = ["", "structure", "character", "style"];

    // Where each engine stage sits in the 0..100 bar of the task.
    private static readonly Dictionary<string, (double From, double To)> Stages = new(StringComparer.OrdinalIgnoreCase)
    {
        ["encode"] = (3, 8),
        ["denoise"] = (8, 88),
        ["decode"] = (88, 96),
        ["mux"] = (96, 99),
    };

    /// <summary>Records the request and starts it. Mode, model and media are checked here, so a bad request is refused before any task exists.</summary>
    public async Task<Sequence> StartAsync(Guid accountId, SequenceBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();

        if (string.IsNullOrWhiteSpace(body.Prompt))
        {
            throw new VideoException(400, "The prompt is required.");
        }

        var parent = body.ParentSequenceId is { } parentId
            ? await db.Set<Sequence>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == parentId, ct) ?? throw new VideoException(404, "Parent sequence not found.")
            : null;
        var mode = ModeOf(body);
        if (mode == SequenceMode.Continuation && parent is null)
        {
            throw new VideoException(400, "A continuation needs 'parentSequenceId'.");
        }

        var route = await models.ResolveAsync(body.Model ?? parent?.ModelId, ct);
        var request = new VideoRequest
        {
            Model = route.ModelId,
            Mode = mode switch
            {
                SequenceMode.Text => VideoMode.Text,
                SequenceMode.Frames => VideoMode.Frames,
                SequenceMode.References => VideoMode.References,
                _ => VideoMode.Continuation,
            },
            Prompt = body.Prompt,
            NegativePrompt = body.NegativePrompt ?? "",
            Width = Limited(body.Width, MaxSize, "width"),
            Height = Limited(body.Height, MaxSize, "height"),
            Frames = Limited(body.Frames, MaxFrames, "frames"),
            Fps = Limited(body.Fps, 120, "fps"),
            Steps = Limited(body.Steps, MaxSteps, "steps"),
            Turbo = body.Turbo == true,
        };
        if (body.Seed is { } seed)
        {
            request.Seed = seed >= 0 ? (ulong)seed : throw new VideoException(400, "The seed must not be negative.");
        }

        if (body.Guidance is { } guidance)
        {
            request.Guidance = float.IsFinite(guidance) ? guidance : throw new VideoException(400, "The guidance must be a number.");
        }

        switch (mode)
        {
            case SequenceMode.Frames:
                if (body.FirstFrameMediaId is null && body.LastFrameMediaId is null)
                {
                    throw new VideoException(400, "Frames mode needs 'firstFrameMediaId' or 'lastFrameMediaId'.");
                }

                break;
            case SequenceMode.References:
                if (body.References is not { Count: > 0 })
                {
                    throw new VideoException(400, "References mode needs at least one reference.");
                }

                break;
            case SequenceMode.Continuation:
                if (parent!.State != JobState.Succeeded || parent.MediaId is null)
                {
                    throw new VideoException(409, "The parent sequence has not produced a video.");
                }

                request.ContinueFromPath = media.PathOf(await Media(db, accountId, parent.MediaId.Value, [MediaKind.Video], ct));
                break;
        }

        if (body.FirstFrameMediaId is { } first)
        {
            request.FirstFramePath = media.PathOf(await Media(db, accountId, first, [MediaKind.Image], ct));
        }

        if (body.LastFrameMediaId is { } last)
        {
            request.LastFramePath = media.PathOf(await Media(db, accountId, last, [MediaKind.Image], ct));
        }

        foreach (var reference in body.References ?? [])
        {
            if (!Roles.Contains(reference.Role ?? ""))
            {
                throw new VideoException(400, $"Unknown reference role '{reference.Role}'. Use one of: structure, character, style.");
            }

            request.References.Add(new Reference
            {
                Path = media.PathOf(await Media(db, accountId, reference.MediaId, [MediaKind.Image, MediaKind.Video], ct)),
                Role = reference.Role ?? "",
            });
        }

        if (body.AudioMediaId is { } audio)
        {
            request.AudioPath = media.PathOf(await Media(db, accountId, audio, [MediaKind.Audio, MediaKind.Video], ct));
        }

        if (body.Loras is { Count: > 8 })
        {
            throw new VideoException(400, "At most 8 LoRAs per sequence.");
        }

        foreach (var lora in body.Loras ?? [])
        {
            if (!float.IsFinite(lora.Weight) || Math.Abs(lora.Weight) > 4)
            {
                throw new VideoException(400, "A LoRA weight must be between -4 and 4.");
            }

            var found = await db.Set<Lora>().OwnedBy(accountId).FirstOrDefaultAsync(l => l.Id == lora.LoraId, ct)
                ?? throw new VideoException(404, $"LoRA {lora.LoraId} not found.");
            if (!File.Exists(found.Path))
            {
                throw new VideoException(409, $"The file of LoRA '{found.Name}' is gone.");
            }

            request.Loras.Add(new LoraWeight { Path = found.Path, Weight = lora.Weight });
        }

        var task = await tasks.CreateAsync(accountId, VideoModels.Module, "sequence", TaskPriority.Batch, ct);
        var sequence = new Sequence
        {
            AccountId = accountId,
            EngineId = route.EngineId,
            ModelId = route.ModelId,
            Mode = mode,
            ParamsJson = JsonSerializer.Serialize(body with { Model = route.ModelId, Mode = mode.ToString().ToLowerInvariant() }, Views.Json),
            State = JobState.Queued,
            TaskId = task.Id,
            ParentSequenceId = parent?.Id,
            CreatedAt = time.GetUtcNow(),
        };
        db.Add(sequence);
        await db.SaveChangesAsync(ct);

        request.OutputPath = media.NewScratchPath(".mp4");
        tasks.Run(task.Id, (progress, token) => RunAsync(sequence, request, progress, token));
        return sequence;
    }

    /// <summary>The sequence continues its parent: same model and settings unless the body says otherwise, mode continuation.</summary>
    public async Task<Sequence> ContinueAsync(Guid accountId, Guid parentId, SequenceBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var parent = await db.Set<Sequence>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == parentId, ct)
            ?? throw new VideoException(404, "Sequence not found.");
        var before = JsonSerializer.Deserialize<SequenceBody>(parent.ParamsJson, Views.Json) ?? new SequenceBody();
        // The frames and references of the parent do not carry over: the previous video is the only visual input.
        var merged = before with
        {
            Mode = nameof(SequenceMode.Continuation),
            Prompt = body.Prompt,
            NegativePrompt = body.NegativePrompt ?? before.NegativePrompt,
            Model = body.Model ?? parent.ModelId,
            ParentSequenceId = parent.Id,
            FirstFrameMediaId = null,
            LastFrameMediaId = null,
            References = body.References,
            AudioMediaId = body.AudioMediaId,
            Loras = body.Loras ?? before.Loras,
            Width = body.Width ?? before.Width,
            Height = body.Height ?? before.Height,
            Frames = body.Frames ?? before.Frames,
            Fps = body.Fps ?? before.Fps,
            Steps = body.Steps ?? before.Steps,
            Seed = body.Seed,
            Guidance = body.Guidance ?? before.Guidance,
            Turbo = body.Turbo ?? before.Turbo,
        };
        return await StartAsync(accountId, merged, ct);
    }

    private static SequenceMode ModeOf(SequenceBody body)
    {
        if (body.Mode is { Length: > 0 } name)
        {
            return Enum.TryParse<SequenceMode>(name, ignoreCase: true, out var mode) && Enum.IsDefined(mode)
                ? mode
                : throw new VideoException(400, "Unknown mode. Use text, frames, references or continuation.");
        }

        return body.ParentSequenceId is not null ? SequenceMode.Continuation
            : body.References is { Count: > 0 } ? SequenceMode.References
            : body.FirstFrameMediaId is not null || body.LastFrameMediaId is not null ? SequenceMode.Frames
            : SequenceMode.Text;
    }

    private static uint Limited(uint? value, uint max, string name) =>
        value is null ? 0 : value <= max ? value.Value : throw new VideoException(400, $"'{name}' must be at most {max}.");

    private static async Task<MediaAsset> Media(BrainDbContext db, Guid accountId, Guid id, MediaKind[] kinds, CancellationToken ct)
    {
        var row = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == id, ct)
            ?? throw new VideoException(404, $"Media {id} not found.");
        return kinds.Contains(row.Kind)
            ? row
            : throw new VideoException(400, $"Media {id} is {row.Kind.ToString().ToLowerInvariant()}, expected {string.Join(" or ", kinds.Select(k => k.ToString().ToLowerInvariant()))}.");
    }

    private async Task<string?> RunAsync(Sequence sequence, VideoRequest request, ITaskProgress progress, CancellationToken ct)
    {
        try
        {
            await Update(sequence.Id, s => s.State = JobState.Running);
            await progress.ReportAsync(0, 100, "queued");
            VideoResult? result = null;
            await using (var lease = await scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), VideoModels.Module, sequence.EngineId, sequence.ModelId, WorkPriority.Batch, sequence.AccountId), ct))
            {
                using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
                using var call = new VideoGrpc.VideoClient(channel).Generate(request, cancellationToken: ct);
                await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
                {
                    if (ev.EventCase == VideoEvent.EventOneofCase.Progress)
                    {
                        await progress.ReportAsync(Percent(ev.Progress), 100, ev.Progress.Stage);
                    }
                    else if (ev.EventCase == VideoEvent.EventOneofCase.Result)
                    {
                        result = ev.Result;
                    }
                }
            }

            if (result is null || !File.Exists(request.OutputPath))
            {
                throw new InvalidOperationException("The engine finished without writing a video.");
            }

            await progress.ReportAsync(99, 100, "import");
            var stored = await media.ImportFileAsync(sequence.AccountId, request.OutputPath, $"sequence-{sequence.Id.ToString("N")[..8]}.mp4", ct);
            var json = JsonSerializer.Serialize(
                new
                {
                    sequenceId = sequence.Id,
                    mediaId = stored.Id,
                    seed = result.Seed,
                    width = result.Width,
                    height = result.Height,
                    frames = result.Frames,
                    fps = result.Fps,
                    durationSeconds = result.DurationSeconds,
                    metricsJson = result.MetricsJson,
                },
                Views.Json);
            await progress.ReportAsync(100, 100, "done");
            // The task ends first: a finished sequence always has a finished task.
            await tasks.CompleteAsync(sequence.TaskId, json, CancellationToken.None);
            await Update(sequence.Id, s =>
            {
                s.State = JobState.Succeeded;
                s.MediaId = stored.Id;
                s.Seed = unchecked((long)result.Seed);
            });
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            File.Delete(request.OutputPath);
            await Update(sequence.Id, s => s.State = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            File.Delete(request.OutputPath);
            var message = ex is RpcException rpc ? rpc.Status.Detail : ex.Message;
            await tasks.FailAsync(sequence.TaskId, message, CancellationToken.None);
            await Update(sequence.Id, s =>
            {
                s.State = JobState.Failed;
                s.Error = message;
            });
            throw;
        }
    }

    /// <summary>The engine's (done, total) of a stage, as a place on the whole 0..100 bar.</summary>
    private static long Percent(Progress p)
    {
        var fraction = p.Total > 0 ? Math.Clamp(p.Done / p.Total, 0, 1) : 0;
        var (from, to) = Stages.GetValueOrDefault(p.Stage, (3, 96));
        return (long)(from + fraction * (to - from));
    }

    private async Task Update(Guid id, Action<Sequence> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Sequence>().IgnoreQueryFilters().FirstOrDefaultAsync(s => s.Id == id) is { } sequence)
        {
            change(sequence);
            if (sequence.State is JobState.Succeeded or JobState.Failed or JobState.Cancelled)
            {
                sequence.EndedAt = time.GetUtcNow();
            }

            await db.SaveChangesAsync();
        }
    }
}
