namespace ServeurIa.Core.Engines;

public enum EngineEventKind
{
    Started,
    Ready,
    Exited,
    Failed,
}

public sealed record EngineEvent(EngineEventKind Kind, EngineInstance Instance);

/// <summary>Launches and stops engine processes. It does not decide where or when: the scheduler does.</summary>
public interface IEngineSupervisor
{
    /// <summary>Instances that run, plus the last failed ones (kept with their log).</summary>
    IReadOnlyCollection<EngineInstance> Instances { get; }

    /// <summary>Raised from background threads, never while holding a supervisor lock.</summary>
    event Action<EngineEvent>? Events;

    /// <summary>
    /// Spawns the process and returns at once (state Starting); await <see cref="EngineInstance.WaitReadyAsync"/>.
    /// The engine gets <c>SERVEURIA_MODELS_JSON</c> for <paramref name="modelId"/>, or for its first ready model.
    /// </summary>
    Task<EngineInstance> StartAsync(string engineId, string profile, IReadOnlyList<int> gpuIndexes, CancellationToken ct, string? modelId = null);

    /// <summary>Shutdown RPC, then SIGTERM (Linux), then kill of the whole process tree.</summary>
    Task StopAsync(EngineInstance instance, TimeSpan grace, CancellationToken ct = default);
}
