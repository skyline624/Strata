using ServeurIa.Core.Domain;

namespace ServeurIa.Core.Tasks;

public sealed record TaskInfo(
    Guid Id,
    Guid AccountId,
    string Module,
    string Kind,
    TaskPriority Priority,
    TaskState State,
    long ProgressDone,
    long ProgressTotal,
    string? Stage,
    string? ResultJson,
    string? Error,
    DateTimeOffset CreatedAt,
    DateTimeOffset? StartedAt,
    DateTimeOffset? EndedAt)
{
    public bool IsTerminal => State is TaskState.Succeeded or TaskState.Failed or TaskState.Cancelled;
}

/// <summary>Reports progress from inside a running task.</summary>
public interface ITaskProgress
{
    Task ReportAsync(long done, long total, string? stage = null);
}

/// <summary>Long-running work tracked in the database, with cancellation and live updates.</summary>
public interface ITaskService
{
    Task<TaskInfo> CreateAsync(Guid accountId, string moduleId, string kind, TaskPriority priority, CancellationToken ct);

    Task<TaskInfo?> GetAsync(Guid id, CancellationToken ct);

    /// <summary>Tasks of one account, newest first.</summary>
    Task<IReadOnlyList<TaskInfo>> ListAsync(Guid accountId, CancellationToken ct);

    /// <summary>Queued to Running. False when the task is already finished or cancelled.</summary>
    Task<bool> StartAsync(Guid id, CancellationToken ct);

    Task ReportProgressAsync(Guid id, long done, long total, string? stage, CancellationToken ct);

    Task CompleteAsync(Guid id, string? resultJson, CancellationToken ct);

    Task FailAsync(Guid id, string message, CancellationToken ct);

    /// <summary>Cancels a queued or running task (the token fires); false if already finished.</summary>
    Task<bool> CancelAsync(Guid id, CancellationToken ct);

    /// <summary>Token that fires when the task is cancelled.</summary>
    CancellationToken TokenFor(Guid id);

    /// <summary>
    /// Runs <paramref name="work"/> in the background: Running, then Succeeded (with the returned JSON),
    /// Failed on exception or Cancelled when the task token fires.
    /// </summary>
    void Run(Guid id, Func<ITaskProgress, CancellationToken, Task<string?>> work);

    /// <summary>Current state, then every change, until the task ends.</summary>
    IAsyncEnumerable<TaskInfo> WatchAsync(Guid id, CancellationToken ct);
}
