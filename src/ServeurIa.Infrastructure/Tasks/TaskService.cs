using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Infrastructure.Tasks;

public static class TaskExtensions
{
    public static IServiceCollection AddTasks(this IServiceCollection services)
    {
        services.AddPersistence();
        services.TryAddSingleton<TaskService>();
        services.TryAddSingleton<ITaskService>(sp => sp.GetRequiredService<TaskService>());
        services.AddHostedService(sp => sp.GetRequiredService<TaskService>());
        return services;
    }
}

/// <summary>
/// Task rows live in the database; cancellation tokens and live watchers live in memory.
/// Updates to one task are serialized so a late progress report never overwrites a cancellation.
/// The in-memory entry of a finished task is dropped after <see cref="EntryRetention"/>.
/// </summary>
public sealed class TaskService(IServiceScopeFactory scopes, TimeProvider time, ILogger<TaskService> logger)
    : ITaskService, IHostedService
{
    private readonly ConcurrentDictionary<Guid, Entry> _entries = new();

    /// <summary>How long a finished task keeps its token and watcher list; late watchers read the row from the database.</summary>
    public TimeSpan EntryRetention { get; set; } = TimeSpan.FromMinutes(5);

    /// <summary>Tasks that still hold in-memory state.</summary>
    public int TrackedEntries => _entries.Count;

    public async Task<TaskInfo> CreateAsync(Guid accountId, string moduleId, string kind, TaskPriority priority, CancellationToken ct)
    {
        var record = new TaskRecord
        {
            AccountId = accountId,
            Module = moduleId,
            Kind = kind,
            Priority = priority,
            State = TaskState.Queued,
            CreatedAt = time.GetUtcNow(),
        };
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        db.Tasks.Add(record);
        await db.SaveChangesAsync(ct);
        return ToInfo(record);
    }

    public async Task<TaskInfo?> GetAsync(Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var record = await db.Tasks.IgnoreQueryFilters().AsNoTracking().FirstOrDefaultAsync(t => t.Id == id, ct);
        return record is null ? null : ToInfo(record);
    }

    public async Task<IReadOnlyList<TaskInfo>> ListAsync(Guid accountId, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var records = await db.Tasks.IgnoreQueryFilters().AsNoTracking()
            .Where(t => t.AccountId == accountId)
            .OrderByDescending(t => t.CreatedAt)
            .Take(200)
            .ToListAsync(ct);
        return records.Select(ToInfo).ToList();
    }

    public async Task<bool> StartAsync(Guid id, CancellationToken ct) =>
        await UpdateAsync(
            id,
            r =>
            {
                if (r.State != TaskState.Queued)
                {
                    return false;
                }

                r.State = TaskState.Running;
                r.StartedAt = time.GetUtcNow();
                return true;
            },
            ct) is not null;

    public Task ReportProgressAsync(Guid id, long done, long total, string? stage, CancellationToken ct) =>
        UpdateAsync(
            id,
            r =>
            {
                r.ProgressDone = done;
                r.ProgressTotal = total;
                r.Stage = stage ?? r.Stage;
                return true;
            },
            ct);

    public Task CompleteAsync(Guid id, string? resultJson, CancellationToken ct) =>
        UpdateAsync(id, r => End(r, TaskState.Succeeded, resultJson, null), ct);

    public Task FailAsync(Guid id, string message, CancellationToken ct) =>
        UpdateAsync(id, r => End(r, TaskState.Failed, null, message), ct);

    public async Task<bool> CancelAsync(Guid id, CancellationToken ct)
    {
        var info = await UpdateAsync(id, r => End(r, TaskState.Cancelled, null, null), ct);
        if (info is null)
        {
            return false;
        }

        await _entries.GetOrAdd(id, _ => new Entry()).Cts.CancelAsync();
        return true;
    }

    public CancellationToken TokenFor(Guid id) => _entries.GetOrAdd(id, _ => new Entry()).Cts.Token;

    public void Run(Guid id, Func<ITaskProgress, CancellationToken, Task<string?>> work)
    {
        var entry = _entries.GetOrAdd(id, _ => new Entry());
        entry.Running = Task.Run(async () =>
        {
            try
            {
                if (!await StartAsync(id, CancellationToken.None))
                {
                    return;
                }

                var result = await work(new Progress(this, id), entry.Cts.Token);
                await CompleteAsync(id, result, CancellationToken.None);
            }
            catch (OperationCanceledException)
            {
                await CancelAsync(id, CancellationToken.None);
            }
            catch (Exception e)
            {
                logger.LogWarning(e, "Task {TaskId} failed", id);
                await FailAsync(id, e.Message, CancellationToken.None);
            }
        });
    }

    public async IAsyncEnumerable<TaskInfo> WatchAsync(Guid id, [EnumeratorCancellation] CancellationToken ct)
    {
        var entry = _entries.GetOrAdd(id, _ => new Entry());
        // Latest wins: a slow reader skips intermediate progress but always sees the final state.
        var channel = Channel.CreateBounded<TaskInfo>(new BoundedChannelOptions(1) { FullMode = BoundedChannelFullMode.DropOldest });
        lock (entry.Watchers)
        {
            entry.Watchers.Add(channel);
        }

        try
        {
            var current = await GetAsync(id, ct);
            if (current is null)
            {
                yield break;
            }

            yield return current;
            if (current.IsTerminal)
            {
                Retire(id, entry);
                yield break;
            }

            await foreach (var info in channel.Reader.ReadAllAsync(ct))
            {
                yield return info;
                if (info.IsTerminal)
                {
                    yield break;
                }
            }
        }
        finally
        {
            lock (entry.Watchers)
            {
                entry.Watchers.Remove(channel);
            }
        }
    }

    public Task StartAsync(CancellationToken cancellationToken) => Task.CompletedTask;

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        foreach (var entry in _entries.Values)
        {
            await entry.Cts.CancelAsync();
        }

        var running = _entries.Values.Select(e => e.Running).OfType<Task>().ToArray();
        try
        {
            await Task.WhenAll(running).WaitAsync(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            // Shutdown grace period over; pending work is failed as "interrupted" at next start.
        }
    }

    private static bool End(TaskRecord r, TaskState state, string? resultJson, string? error)
    {
        r.State = state;
        r.ResultJson = resultJson;
        r.Error = error;
        return true;
    }

    /// <summary>Applies <paramref name="mutate"/> to an unfinished task; null when missing, finished, or refused.</summary>
    private async Task<TaskInfo?> UpdateAsync(Guid id, Func<TaskRecord, bool> mutate, CancellationToken ct)
    {
        var entry = _entries.GetOrAdd(id, _ => new Entry());
        await entry.Gate.WaitAsync(ct);
        try
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var record = await db.Tasks.IgnoreQueryFilters().FirstOrDefaultAsync(t => t.Id == id, ct);
            if (record is null || ToInfo(record).IsTerminal)
            {
                Retire(id, entry);
                return null;
            }

            if (!mutate(record))
            {
                return null;
            }

            if (ToInfo(record).IsTerminal)
            {
                record.EndedAt = time.GetUtcNow();
            }

            await db.SaveChangesAsync(ct);
            var info = ToInfo(record);
            Publish(entry, info);
            if (info.IsTerminal)
            {
                Retire(id, entry);
            }

            return info;
        }
        finally
        {
            entry.Gate.Release();
        }
    }

    /// <summary>Forgets the entry of a finished task once <see cref="EntryRetention"/> has passed.</summary>
    private void Retire(Guid id, Entry entry) =>
        _ = Task.Delay(EntryRetention, time).ContinueWith(
            _ => _entries.TryRemove(new KeyValuePair<Guid, Entry>(id, entry)),
            TaskScheduler.Default);

    private static void Publish(Entry entry, TaskInfo info)
    {
        lock (entry.Watchers)
        {
            foreach (var watcher in entry.Watchers)
            {
                watcher.Writer.TryWrite(info);
            }
        }
    }

    private static TaskInfo ToInfo(TaskRecord r) => new(
        r.Id, r.AccountId, r.Module, r.Kind, r.Priority, r.State, r.ProgressDone, r.ProgressTotal,
        r.Stage, r.ResultJson, r.Error, r.CreatedAt, r.StartedAt, r.EndedAt);

    private sealed class Entry
    {
        public CancellationTokenSource Cts { get; } = new();

        public SemaphoreSlim Gate { get; } = new(1, 1);

        public List<Channel<TaskInfo>> Watchers { get; } = [];

        public Task? Running { get; set; }
    }

    private sealed class Progress(TaskService service, Guid id) : ITaskProgress
    {
        public Task ReportAsync(long done, long total, string? stage = null) =>
            service.ReportProgressAsync(id, done, total, stage, CancellationToken.None);
    }
}
