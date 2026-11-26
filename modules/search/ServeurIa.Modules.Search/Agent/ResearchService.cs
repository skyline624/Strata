using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Search.Domain;
using ServeurIa.Modules.Search.Providers;

namespace ServeurIa.Modules.Search.Agent;

/// <summary>
/// Starts researches and keeps their records. A research is a task (Interactive: somebody waits for it) that runs
/// <see cref="ResearchAgent"/>; the record is updated as it goes and survives the task for the retention time.
/// </summary>
public sealed class ResearchService(
    IServiceScopeFactory scopes,
    ITaskService tasks,
    ISearchProvider provider,
    TimeProvider time) : IDisposable
{
    public const int MaxQuestionChars = 2000;

    private static readonly string[] SourceKinds = ["web", "academic", "discussions", "onion"];
    private readonly SemaphoreSlim _sessions = new(1, 1);

    /// <summary>Checks the request, records it and starts the task. A bad request is refused before any task exists.</summary>
    public Task<Research> StartAsync(Guid accountId, ResearchBody body, CancellationToken ct) =>
        StartAsync(accountId, body, null, [], ct);

    public async Task<IReadOnlyList<Research>> SessionAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var rows = scope.ServiceProvider.GetRequiredService<BrainDbContext>().Set<Research>().OwnedBy(accountId).AsNoTracking();
        var turn = await rows.FirstOrDefaultAsync(r => r.Id == id, ct) ?? throw new SearchException(404, "Not found");
        var session = await SessionRows(rows, turn.SessionRootId ?? turn.Id)
            .OrderBy(r => r.SessionRootId != null).ThenBy(r => r.CreatedAt).ThenBy(r => r.Id).ToListAsync(ct);
        return session.Count > 0 ? session : throw new SearchException(404, "Not found");
    }

    public async Task<Research> FollowUpAsync(Guid accountId, Guid id, ResearchBody body, CancellationToken ct)
    {
        await _sessions.WaitAsync(ct);
        try
        {
            var session = await SessionAsync(accountId, id, ct);
            if (session.Any(r => r.State is JobState.Queued or JobState.Running))
            {
                throw new SearchException(409, "A search is already running in this session.");
            }

            var root = session[0];
            var last = session[^1];
            var history = session.Skip(1).Where(r => r.State == JobState.Succeeded).TakeLast(5).Prepend(root)
                .Select(r => new ResearchTurn(r.Question, r.State == JobState.Succeeded ? LimitExcerpt(r.Answer) : null,
                    (JsonSerializer.Deserialize<SourceDto[]>(r.SourcesJson, Views.Json) ?? []).Take(6).ToArray())).ToArray();
            return await StartAsync(accountId, body with
            {
                Mode = body.Mode ?? last.Mode,
                Sources = body.Sources ?? JsonSerializer.Deserialize<List<string>>(last.SourceKindsJson),
                Instructions = body.Instructions ?? last.Instructions,
                Language = body.Language ?? last.Language,
            }, root.Id, history, ct);
        }
        finally
        {
            _sessions.Release();
        }
    }

    public void Dispose() => _sessions.Dispose();

    private static string? LimitExcerpt(string? text) => text is { Length: > 2400 } ? text[..2400] : text;

    private static IQueryable<Research> SessionRows(IQueryable<Research> rows, Guid id) =>
        rows.Where(r => r.Id == id || r.SessionRootId == id);

    private async Task<Research> StartAsync(Guid accountId, ResearchBody body, Guid? sessionRootId, IReadOnlyList<ResearchTurn> history, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(body.Question))
        {
            throw new SearchException(400, "The question is required.");
        }

        if (body.Question.Length > MaxQuestionChars)
        {
            throw new SearchException(400, $"The question must be at most {MaxQuestionChars} characters.");
        }

        var mode = (body.Mode ?? "balanced").Trim().ToLowerInvariant();
        if (!ModeProfile.Names.Contains(mode))
        {
            throw new SearchException(400, $"Unknown mode '{body.Mode}'. Use one of: {string.Join(", ", ModeProfile.Names)}.");
        }

        var kinds = (body.Sources is { Count: > 0 } ? body.Sources : ["web"]).Select(s => s.Trim().ToLowerInvariant()).Distinct().ToList();
        if (kinds.FirstOrDefault(k => !SourceKinds.Contains(k)) is { } unknown)
        {
            throw new SearchException(400, $"Unknown source '{unknown}'. Use one of: {string.Join(", ", SourceKinds)}.");
        }

        if (body.Language is { Length: > 0 } language && language.Length != 2)
        {
            throw new SearchException(400, "The language must be a two-letter code such as 'fr'.");
        }

        if (!provider.IsConfigured)
        {
            throw SearchException.Unavailable("Web search is not available: SearXNG is not configured (enable the 'search' profile, see docs/guide/search.md).");
        }

        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var task = await tasks.CreateAsync(accountId, SearchModule.ModuleId, "research", TaskPriority.Interactive, ct);
        var research = new Research
        {
            AccountId = accountId,
            SessionRootId = sessionRootId,
            Question = body.Question.Trim(),
            Mode = mode,
            SourceKindsJson = JsonSerializer.Serialize(kinds),
            Instructions = string.IsNullOrWhiteSpace(body.Instructions) ? null : body.Instructions.Trim(),
            Language = body.Language?.ToLowerInvariant(),
            State = JobState.Queued,
            TaskId = task.Id,
            CreatedAt = time.GetUtcNow(),
        };
        db.Add(research);
        try
        {
            await db.SaveChangesAsync(ct);
        }
        catch
        {
            await tasks.CancelAsync(task.Id, CancellationToken.None);
            throw;
        }

        var request = new ResearchRequest(research.Question, mode, kinds, research.Instructions, research.Language, history);
        tasks.Run(task.Id, (progress, token) => RunAsync(research.Id, task.Id, accountId, request, progress, token));
        return research;
    }

    /// <summary>The record, whoever owns it: callers that answer a user check <c>AccountId</c> themselves.</summary>
    public async Task<Research?> GetAsync(Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        return await scope.ServiceProvider.GetRequiredService<BrainDbContext>().Set<Research>().IgnoreQueryFilters().AsNoTracking().FirstOrDefaultAsync(r => r.Id == id, ct);
    }

    /// <summary>Deletes the record of the current account. A research still running is cancelled first.</summary>
    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await _sessions.WaitAsync(ct);
        try
        {
            await using var scope = scopes.CreateAsyncScope();
            var rows = scope.ServiceProvider.GetRequiredService<BrainDbContext>().Set<Research>().OwnedBy(accountId);
            var research = await rows.AsNoTracking().FirstOrDefaultAsync(r => r.Id == id, ct)
                ?? throw new SearchException(404, "Not found");
            var selected = research.SessionRootId is null ? SessionRows(rows, id) : rows.Where(r => r.Id == id);
            foreach (var taskId in await selected.Select(r => r.TaskId).ToListAsync(ct))
            {
                await tasks.CancelAsync(taskId, ct);
            }

            await rows.Where(r => r.Id == id).ExecuteDeleteAsync(ct);
        }
        finally
        {
            _sessions.Release();
        }
    }

    /// <summary>
    /// Waits until the task of a research ends, at most <paramref name="seconds"/>, and returns the record as it is then. Used by the
    /// MCP tools, whose callers want the answer in one call when it is quick.
    /// </summary>
    public async Task<Research> WaitAsync(Research research, int seconds, CancellationToken ct)
    {
        if (seconds > 0)
        {
            using var limit = CancellationTokenSource.CreateLinkedTokenSource(ct);
            limit.CancelAfter(TimeSpan.FromSeconds(seconds));
            try
            {
                await foreach (var info in tasks.WatchAsync(research.TaskId, limit.Token))
                {
                    if (info.IsTerminal)
                    {
                        break;
                    }
                }
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                // Out of time: the caller gets the research as it stands, and its id to ask again.
            }
        }

        return await GetAsync(research.Id, ct) ?? research;
    }

    private async Task<string?> RunAsync(Guid id, Guid taskId, Guid accountId, ResearchRequest request, ITaskProgress progress, CancellationToken ct)
    {
        try
        {
            await Update(id, r => r.State = JobState.Running);
            await progress.ReportAsync(0, 100, "queued");
            ResearchResult result;
            using var sink = new Sink(this, id);
            await using (var scope = scopes.CreateAsyncScope())
            {
                result = await scope.ServiceProvider.GetRequiredService<ResearchAgent>().RunAsync(accountId, request, progress, ct, sink);
            }

            // A late partial must not overwrite the final record.
            await sink.CloseAsync();

            var json = JsonSerializer.Serialize(new { researchId = id }, Views.Json);
            // The record is final before the task ends, so whoever waits for the task reads the finished record.
            await Update(id, r =>
            {
                r.State = JobState.Succeeded;
                r.PartialAnswer = null;
                r.Answer = result.Answer;
                r.Language = result.Language;
                r.SourcesJson = JsonSerializer.Serialize(result.Sources.Select(Views.ToDto), Views.Json);
                r.WarningsJson = JsonSerializer.Serialize(result.Warnings);
                r.TimingsJson = JsonSerializer.Serialize(result.Timings);
            });
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await Update(id, r => r.State = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            await Update(id, r =>
            {
                r.State = JobState.Failed;
                r.Error = SearchErrors.Describe(ex)?.Message ?? ex.Message;
            });
            throw;
        }
    }

    /// <summary>Saves what the agent reports while it runs, one write at a time and always the latest state.</summary>
    private sealed class Sink(ResearchService service, Guid id) : IResearchSink, IDisposable
    {
        private readonly SemaphoreSlim _gate = new(1, 1);
        private bool _closed;

        public async Task TraceChangedAsync(ResearchTrace trace)
        {
            await _gate.WaitAsync();
            try
            {
                if (!_closed)
                {
                    var json = JsonSerializer.Serialize(trace.Snapshot(), Views.Json);
                    await service.Update(id, r => r.TraceJson = json);
                }
            }
            finally
            {
                _gate.Release();
            }
        }

        public async Task PartialAnswerAsync(string text)
        {
            await _gate.WaitAsync();
            try
            {
                if (!_closed)
                {
                    await service.Update(id, r => r.PartialAnswer = text);
                }
            }
            finally
            {
                _gate.Release();
            }
        }

        public void Dispose() => _gate.Dispose();

        public async Task CloseAsync()
        {
            await _gate.WaitAsync();
            _closed = true;
            _gate.Release();
        }
    }

    /// <summary>Applies a change to the record; null when it no longer exists.</summary>
    private async Task<Research?> Update(Guid id, Action<Research> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Research>().IgnoreQueryFilters().FirstOrDefaultAsync(r => r.Id == id) is not { } research)
        {
            return null;
        }

        change(research);
        if (research.State is JobState.Succeeded or JobState.Failed or JobState.Cancelled)
        {
            research.EndedAt = time.GetUtcNow();
        }

        await db.SaveChangesAsync();
        return research;
    }
}

/// <summary>Tasks left running by a restart are failed by the core; their researches must not stay "Running".</summary>
internal sealed class InterruptedResearches(IServiceScopeFactory scopes, TimeProvider time) : IHostedService
{
    public async Task StartAsync(CancellationToken cancellationToken)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var now = time.GetUtcNow();
        await db.Set<Research>().IgnoreQueryFilters()
            .Where(r => r.State == JobState.Queued || r.State == JobState.Running)
            .ExecuteUpdateAsync(s => s.SetProperty(x => x.State, JobState.Failed).SetProperty(x => x.Error, "interrupted by restart").SetProperty(x => x.EndedAt, now), cancellationToken);
    }

    public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
}

/// <summary>Deletes the researches older than the retention setting, at start and every few hours.</summary>
public sealed class ResearchRetention(IServiceScopeFactory scopes, SearchSettingsService settings, TimeProvider time) : BackgroundService
{
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromHours(6), time);
        do
        {
            try
            {
                await PurgeAsync(stoppingToken);
            }
            catch (Exception e) when (e is DbUpdateException or InvalidOperationException or Microsoft.Data.Sqlite.SqliteException)
            {
                // Try again at the next tick.
            }
        }
        while (await timer.WaitForNextTickAsync(stoppingToken));
    }

    /// <summary>Deletes what is past retention; returns how many.</summary>
    public async Task<int> PurgeAsync(CancellationToken ct)
    {
        var days = (await settings.GetAsync(ct)).RetentionDays;
        if (days <= 0)
        {
            return 0;
        }

        var limit = time.GetUtcNow().AddDays(-days);
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var rows = db.Set<Research>().IgnoreQueryFilters();
        return await rows.Where(r => r.SessionRootId == null && r.CreatedAt < limit && r.State != JobState.Queued && r.State != JobState.Running
                && !rows.Any(turn => turn.SessionRootId == r.Id
                    && (turn.CreatedAt >= limit || turn.State == JobState.Queued || turn.State == JobState.Running)))
            .ExecuteDeleteAsync(ct);
    }
}
