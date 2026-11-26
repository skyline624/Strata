using System.Text.Json.Serialization;

namespace ServeurIa.Core.Engines;

[JsonConverter(typeof(JsonStringEnumConverter))]
public enum InstanceState
{
    Starting,
    Ready,
    Stopping,
    Stopped,
    Failed,
    Suspending,
    Sleeping,
    Resuming,
}

public sealed class EngineStartException(string message) : Exception(message);

/// <summary>Last output lines of an engine process, kept in a ring buffer.</summary>
public sealed class EngineLog(int capacity = 200)
{
    private readonly Lock _gate = new();
    private readonly Queue<string> _lines = new();

    public void Add(string line)
    {
        lock (_gate)
        {
            if (_lines.Count == capacity)
            {
                _lines.Dequeue();
            }

            _lines.Enqueue(line);
        }
    }

    public IReadOnlyList<string> Snapshot()
    {
        lock (_gate)
        {
            return [.. _lines];
        }
    }
}

/// <summary>
/// One running (or finished) engine process. The state is driven by the supervisor only;
/// everyone else reads it and awaits <see cref="WaitReadyAsync"/>.
/// </summary>
public sealed class EngineInstance
{
    private readonly TaskCompletionSource _ready = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Lock _gate = new();
    private InstanceState _state = InstanceState.Starting;

    public EngineInstance(string engineId, string profile, IReadOnlyList<int> gpuIndexes, string socketPath)
    {
        EngineId = engineId;
        Profile = profile;
        GpuIndexes = gpuIndexes;
        SocketPath = socketPath;
        // A start that nobody awaits must not leave an unobserved exception behind.
        _ = _ready.Task.ContinueWith(static t => _ = t.Exception, TaskContinuationOptions.OnlyOnFaulted);
    }

    public Guid Id { get; } = Guid.NewGuid();

    public string EngineId { get; }

    public string Profile { get; }

    public IReadOnlyList<int> GpuIndexes { get; }

    /// <summary>Unix socket the engine listens on; open a gRPC channel with it.</summary>
    public string SocketPath { get; }

    public DateTimeOffset StartedAt { get; } = DateTimeOffset.UtcNow;

    public int? ProcessId { get; set; }

    public int? ExitCode { get; private set; }

    public string? FailureReason { get; private set; }

    public EngineLog Log { get; } = new();

    public InstanceState State
    {
        get
        {
            lock (_gate)
            {
                return _state;
            }
        }
    }

    public Task WaitReadyAsync(CancellationToken ct) => _ready.Task.WaitAsync(ct);

    public bool MarkReady() => Transition(InstanceState.Ready, null, null, [InstanceState.Starting]);

    public bool MarkStopping() => Transition(InstanceState.Stopping, null, null, [InstanceState.Starting, InstanceState.Ready]);

    public bool MarkStopped(int? exitCode) =>
        Transition(InstanceState.Stopped, null, exitCode, [InstanceState.Starting, InstanceState.Ready, InstanceState.Stopping]);

    public bool MarkFailed(string reason, int? exitCode) =>
        Transition(InstanceState.Failed, reason, exitCode, [InstanceState.Starting, InstanceState.Ready]);

    private bool Transition(InstanceState to, string? reason, int? exitCode, InstanceState[] from)
    {
        lock (_gate)
        {
            if (Array.IndexOf(from, _state) < 0)
            {
                return false;
            }

            _state = to;
            ExitCode = exitCode ?? ExitCode;
            FailureReason = reason ?? FailureReason;
            if (to == InstanceState.Ready)
            {
                _ready.TrySetResult();
            }
            else if (to is InstanceState.Stopped or InstanceState.Failed)
            {
                // No-op when the engine had already been ready.
                _ready.TrySetException(new EngineStartException(reason ?? $"engine {EngineId} stopped before it was ready"));
            }

            return true;
        }
    }
}
