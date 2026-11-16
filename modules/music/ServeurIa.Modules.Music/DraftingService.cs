using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>
/// The local model drafts what a person would write by hand: five title proposals per track and for the video, the prompt of the
/// background scene and of its movement, and the introduction of the description. Everything goes through <see cref="ILlmClient"/>
/// (temperature 0.9, JSON, no thinking). A task runs the calls one after the other: each call takes an Interactive lease of an LLM
/// engine for the length of its answer only, and the lease is released between calls so GPU jobs interleave (the lease priority is
/// the one of <see cref="ILlmClient"/>: somebody is waiting at the screen). Proposals and prompts are saved as they come, so a failure
/// keeps what was done. Stages: <c>track titles n/N</c>, <c>video titles</c>, <c>scene</c>, <c>description</c>, <c>done</c>.
/// </summary>
public sealed class DraftingService(IServiceScopeFactory scopes, ITaskService tasks, PlaylistJobs jobs)
{
    public const string TrackTitles = "trackTitles";
    public const string VideoTitles = "videoTitles";
    public const string Scene = "scene";
    public const string Description = "description";

    public static readonly IReadOnlyList<string> AllParts = [TrackTitles, VideoTitles, Scene, Description];

    /// <summary>The model is asked up to this many times for an answer it can use.</summary>
    private const int Attempts = 3;

    private const int MaxTokens = 1024;

    private static readonly LlmOptions Options = new() { Temperature = 0.9f, Json = true, ReasoningOff = true };

    public async Task<Playlist> StartAsync(Guid accountId, Guid playlistId, DraftBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var playlist = await PlaylistService.FindAsync(db, accountId, playlistId, ct);
        if (Views.Running(playlist.DraftState))
        {
            throw new MusicException(409, "A drafting of this playlist is already running.");
        }

        var parts = (body.Parts is { Count: > 0 } wanted ? wanted : AllParts).Select(p => AllParts.FirstOrDefault(a => a.Equals(p, StringComparison.OrdinalIgnoreCase)) ?? throw new MusicException(400, $"Unknown part '{p}'. Use {string.Join(", ", AllParts)}.")).Distinct().ToList();
        var tracks = await PlaylistService.TracksAsync(db, accountId, playlistId, ct);
        if (tracks.Count == 0 && parts.Any(p => p != Description))
        {
            throw new MusicException(409, "Add tracks first.");
        }

        var only = body.TrackIds is { Count: > 0 } ids ? ids.Distinct().ToList() : null;
        if (only?.FirstOrDefault(id => tracks.All(t => t.Id != id)) is { } unknown && unknown != Guid.Empty)
        {
            throw new MusicException(404, $"Track {unknown} not found.");
        }

        var task = await tasks.CreateAsync(accountId, MusicModule.ModuleId, "draft", TaskPriority.Batch, ct);
        var started = await jobs.UpdateAsync(playlistId, p =>
        {
            p.DraftState = JobState.Queued;
            p.DraftTaskId = task.Id;
            p.DraftError = null;
        });

        tasks.Run(task.Id, (progress, token) => RunAsync(accountId, playlistId, task.Id, parts, only, body.Model, progress, token));
        return started ?? playlist;
    }

    private async Task<string?> RunAsync(
        Guid accountId, Guid playlistId, Guid taskId, IReadOnlyList<string> parts, IReadOnlyList<Guid>? only, string? model, ITaskProgress progress, CancellationToken ct)
    {
        try
        {
            await jobs.UpdateAsync(playlistId, p => p.DraftState = JobState.Running);
            var done = new List<string>();
            var targetCount = (await ContextAsync(accountId, playlistId, ct)).Tracks.Count(t => only is null || only.Contains(t.Id));
            var steps = parts.Sum(p => p == TrackTitles ? targetCount : 1);
            var step = 0L;
            async Task Report(string stage) => await progress.ReportAsync(98 * step++ / Math.Max(1, steps), 100, stage);

            foreach (var part in parts)
            {
                var context = await ContextAsync(accountId, playlistId, ct);
                switch (part)
                {
                    case TrackTitles:
                        var targets = context.Tracks.Where(t => only is null || only.Contains(t.Id)).ToList();
                        for (var i = 0; i < targets.Count; i++)
                        {
                            await Report($"track titles {i + 1}/{targets.Count}");
                            var track = targets[i];
                            var forbidden = Prompts.ForbiddenForTrack(context, track);
                            var titles = await AskAsync(accountId, model, Prompts.TrackTitles(context, track), a => Prompts.FilterTitles(Prompts.ReadTitles(a), forbidden, Prompts.TrackTitleMax), $"track {track.Position + 1}", ct);
                            await SaveTrackAsync(accountId, track.Id, titles);
                            context = await ContextAsync(accountId, playlistId, ct);
                        }

                        break;
                    case VideoTitles:
                        await Report("video titles");
                        var videoForbidden = Prompts.ForbiddenForVideo(context);
                        var proposals = await AskAsync(accountId, model, Prompts.VideoTitles(context), a => Prompts.FilterTitles(Prompts.ReadTitles(a), videoForbidden, Prompts.VideoTitleMax), "video titles", ct);
                        await jobs.UpdateAsync(playlistId, p => p.VideoTitleProposals = [.. proposals]);
                        break;
                    case Scene:
                        await Report("scene");
                        var scene = await AskAsync(accountId, model, Prompts.Scene(context), a => Prompts.ReadScene(a) is { } s ? new SceneDraft(s.Image, s.Motion) : null, "scene", ct);
                        await jobs.UpdateAsync(playlistId, p =>
                        {
                            p.ScenePrompt = scene.Image;
                            p.MotionPrompt = scene.Motion.Length > 0 ? scene.Motion : p.MotionPrompt;
                        });
                        break;
                    default:
                        await Report("description");
                        var hook = await AskAsync(accountId, model, Prompts.Description(context), a => Prompts.ReadHook(a) is { } h ? new HookDraft(h.Hook, h.PerfectFor) : null, "description", ct);
                        await jobs.UpdateAsync(playlistId, p => p.Description = Prompts.AssembleDescription(Prompts.VideoTitleOf(p), hook.Hook, p.ChaptersText, hook.PerfectFor));
                        break;
                }

                done.Add(part);
            }

            var json = JsonSerializer.Serialize(new { playlistId, parts = done }, Views.Json);
            await progress.ReportAsync(100, 100, "done");
            await tasks.CompleteAsync(taskId, json, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p => p.DraftState = JobState.Succeeded);
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await jobs.UpdateAsync(playlistId, p => p.DraftState = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            await tasks.FailAsync(taskId, ex.Message, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p =>
            {
                p.DraftState = JobState.Failed;
                p.DraftError = ex.Message;
            });
            throw;
        }
    }

    /// <summary>
    /// Asks until the answer is a JSON object <paramref name="read"/> can use (at most <see cref="Attempts"/> times): the contract of
    /// the engines has no JSON mode, so the answer is checked here. A refusal to answer in JSON is a failure of the drafting.
    /// </summary>
    private async Task<T> AskAsync<T>(Guid accountId, string? model, IReadOnlyList<DraftMessage> messages, Func<JsonElement, T?> read, string what, CancellationToken ct)
        where T : class
    {
        await using var scope = scopes.CreateAsyncScope();
        var llm = scope.ServiceProvider.GetRequiredService<ILlmClient>();
        var turns = messages.Select(m => (m.Role, m.Text)).ToList();
        for (var attempt = 1; attempt <= Attempts; attempt++)
        {
            var answer = string.Concat(await llm.CompleteAsync(accountId, model, turns, MaxTokens, Options, ct).ToListAsync(ct));
            if (LlmJson.TryParseObject(answer, out var value) && read(value) is { } result && !(result is IReadOnlyCollection<string> { Count: 0 }))
            {
                return result;
            }
        }

        throw new InvalidOperationException($"The model did not give a usable answer for the {what} after {Attempts} attempts.");
    }

    private sealed record SceneDraft(string Image, string Motion);

    private sealed record HookDraft(string Hook, string PerfectFor);

    private async Task<Prompts.Context> ContextAsync(Guid accountId, Guid playlistId, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var playlist = await PlaylistService.FindAsync(db, accountId, playlistId, ct);
        var tracks = await PlaylistService.TracksAsync(db, accountId, playlistId, ct);
        // The length of a track is the one of its retained take, else of its first take.
        var takeOf = tracks.ToDictionary(t => t.Id, t => t.RetainedTakeMediaId ?? t.Takes.FirstOrDefault());
        var ids = takeOf.Values.Where(v => v != Guid.Empty).ToList();
        var lengths = await db.Set<MediaAsset>().OwnedBy(accountId).Where(m => ids.Contains(m.Id) && m.DurationSeconds != null).ToDictionaryAsync(m => m.Id, m => m.DurationSeconds!.Value, ct);
        return new Prompts.Context(playlist, tracks, tracks.Where(t => lengths.ContainsKey(takeOf[t.Id])).ToDictionary(t => t.Id, t => lengths[takeOf[t.Id]]));
    }

    private async Task SaveTrackAsync(Guid accountId, Guid trackId, IReadOnlyList<string> titles)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<PlaylistTrack>().OwnedBy(accountId).FirstOrDefaultAsync(t => t.Id == trackId) is { } track)
        {
            track.TitleProposals = [.. titles];
            await db.SaveChangesAsync();
        }
    }
}
