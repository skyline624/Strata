using System.Text.Json.Serialization;
using ServeurIa.Core.Engines;

namespace ServeurIa.Core.Scheduling;

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum WorkPriority
{
    Interactive,
    Batch,
}

/// <summary>A demand for an engine. <see cref="EngineId"/> null means "any engine of <see cref="Module"/>".</summary>
public sealed record WorkRequest(
    Guid Id,
    string Module,
    string? EngineId,
    string? ModelId,
    WorkPriority Priority,
    Guid AccountId,
    int? EstimatedVramMib = null);

/// <summary>The right to use an engine instance. Dispose it to release; the engine then becomes evictable.</summary>
public sealed class Lease : IAsyncDisposable
{
    private readonly Func<Lease, ValueTask> _release;
    private int _released;

    public Lease(Guid id, EngineInstance instance, IReadOnlyList<int> gpus, Func<Lease, ValueTask> release)
    {
        Id = id;
        Instance = instance;
        Gpus = gpus;
        _release = release;
    }

    public Guid Id { get; }

    public EngineInstance Instance { get; }

    public IReadOnlyList<int> Gpus { get; }

    public ValueTask DisposeAsync() =>
        Interlocked.Exchange(ref _released, 1) == 0 ? _release(this) : ValueTask.CompletedTask;
}

/// <summary>The request can never be served on this host (unknown engine, not enough hardware...).</summary>
public sealed class SchedulerRejectedException(string reason) : Exception(reason);

/// <summary>An engine instance as the scheduler sees it. <see cref="Leases"/> counts active and pending leases.</summary>
public sealed record PlacedInstance(
    Guid Id,
    string EngineId,
    string? ModelId,
    InstanceState State,
    IReadOnlyList<int> Gpus,
    int VramMibPerGpu,
    int HostRamMib,
    int Leases,
    int MaxConcurrency,
    DateTimeOffset LastUsedAt,
    int? ProcessId = null);

public sealed record QueueEntry(
    Guid RequestId,
    string Module,
    string? EngineId,
    string? ModelId,
    WorkPriority Priority,
    Guid AccountId,
    DateTimeOffset EnqueuedAt,
    string? WaitReason);

public sealed record GpuView(int Index, string Name, int VramTotalMib, int VramFreeMib, int TemperatureC, IReadOnlyList<Guid> Owners);

/// <summary>What <c>GET /api/scheduler</c> returns and the SSE stream pushes.</summary>
public sealed record SchedulerSnapshot(
    DateTimeOffset At,
    string ActiveProfile,
    IReadOnlyList<QueueEntry> Queue,
    IReadOnlyList<PlacedInstance> Instances,
    IReadOnlyList<GpuView> Gpus);

public interface IScheduler
{
    /// <summary>Waits in line (Interactive before Batch, FIFO inside a priority) until an engine is ready for the request.</summary>
    /// <exception cref="SchedulerRejectedException">The request can never be served.</exception>
    /// <exception cref="EngineStartException">The engine failed to start.</exception>
    Task<Lease> AcquireAsync(WorkRequest request, CancellationToken ct);

    SchedulerSnapshot Snapshot { get; }

    /// <summary>The current snapshot, then one after every change (slow readers skip intermediate ones).</summary>
    IAsyncEnumerable<SchedulerSnapshot> SubscribeAsync(CancellationToken ct);

    /// <summary>Completes once no engine runs on a card its profile forbids (leased ones finish first).</summary>
    Task DrainDisallowedAsync(CancellationToken ct);
}
