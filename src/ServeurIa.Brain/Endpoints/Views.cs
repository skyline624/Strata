using System.Text.Json.Serialization;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Brain.Endpoints;

// Response shapes of the admin API, the contract the console (web/src/api/types.ts) is written against.

public sealed record EngineView(
    string Id,
    string Module,
    string Version,
    EngineRequirements Requirements,
    IReadOnlyCollection<string> Profiles,
    IReadOnlyList<string> Models,
    bool Installed = true);

public sealed record ModuleView(string Id, bool Enabled);

public sealed record ProfileView(
    string Name,
    string EngineArgsProfile,
    IReadOnlyDictionary<string, IReadOnlyList<string>> AllowedEngines,
    bool Active)
{
    public static ProfileView From(Profile p, string active) => new(p.Name, p.EngineArgsProfile, p.AllowedEngines, p.Name == active);
}

public sealed record QueueItemView(Guid Id, string Module, string? EngineId, string? ModelId, WorkPriority Priority, DateTimeOffset WaitingSince, string? Reason);

/// <summary>The engine state, except <c>Busy</c> (ready with a lease) and <c>Exited</c> (stopped).</summary>
[JsonConverter(typeof(JsonStringEnumConverter))]
public enum InstanceViewState
{
    Starting,
    Ready,
    Busy,
    Stopping,
    Failed,
    Exited,
    Sleeping,
}

/// <summary><c>None</c> until a download or import starts.</summary>
[JsonConverter(typeof(JsonStringEnumConverter))]
public enum ModelViewState
{
    None,
    Downloading,
    Verifying,
    Ready,
    Failed,
}

public sealed record InstanceView(
    Guid Id,
    string EngineId,
    string? ModelId,
    InstanceViewState State,
    IReadOnlyList<int> GpuIndexes,
    int ActiveLeases,
    int MaxConcurrency,
    int? ProcessId,
    int? ExitCode,
    string? FailureReason,
    IReadOnlyList<string> LogTail,
    StopReason? StopReason = null);

/// <summary>What the scheduler setting endpoints exchange. <c>IdleTimeoutSeconds</c>: an engine without a lease for longer is unloaded; 0 = never.</summary>
public sealed record SchedulerSettings(int IdleTimeoutSeconds);

public sealed record SchedulerView(
    DateTimeOffset At,
    string ActiveProfile,
    IReadOnlyList<QueueItemView> Queue,
    IReadOnlyList<InstanceView> Instances,
    IReadOnlyList<GpuView> Gpus)
{
    private const int LogLinesShown = 20;

    public static SchedulerView From(SchedulerSnapshot s, IEngineSupervisor supervisor)
    {
        var running = supervisor.Instances.ToDictionary(i => i.Id);
        return new SchedulerView(
            s.At,
            s.ActiveProfile,
            [.. s.Queue.Select(q => new QueueItemView(q.RequestId, q.Module, q.EngineId, q.ModelId, q.Priority, q.EnqueuedAt, q.WaitReason))],
            [.. s.Instances.Select(i =>
            {
                running.TryGetValue(i.Id, out var live);
                return new InstanceView(
                    i.Id,
                    i.EngineId,
                    i.ModelId,
                    i.State switch
                    {
                        InstanceState.Ready when i.Leases > 0 => InstanceViewState.Busy,
                        InstanceState.Ready => InstanceViewState.Ready,
                        InstanceState.Starting or InstanceState.Resuming => InstanceViewState.Starting,
                        InstanceState.Suspending => InstanceViewState.Busy,
                        InstanceState.Sleeping => InstanceViewState.Sleeping,
                        InstanceState.Stopping => InstanceViewState.Stopping,
                        InstanceState.Failed => InstanceViewState.Failed,
                        _ => InstanceViewState.Exited,
                    },
                    i.Gpus,
                    i.Leases,
                    i.MaxConcurrency,
                    i.ProcessId,
                    live?.ExitCode,
                    live?.FailureReason,
                    live is null ? [] : [.. live.Log.Snapshot().TakeLast(LogLinesShown)],
                    i.StopReason);
            })],
            s.Gpus);
    }
}

public sealed record ModelView(
    string EngineId,
    string ModelId,
    string Module,
    string LicenseId,
    string? LicenseUrl,
    bool LicenseAccepted,
    ModelViewState State,
    long Bytes,
    long DownloadedBytes,
    string? Error,
    string Repo,
    string Revision,
    IReadOnlyList<ModelFileStatus> Files)
{
    /// <summary>What a watcher cares about; the file list is compared by reference.</summary>
    [JsonIgnore]
    public (ModelViewState State, long DownloadedBytes, string? Error) Progress => (State, DownloadedBytes, Error);

    public static bool IsBusy(ModelViewState state) => state is ModelViewState.Downloading or ModelViewState.Verifying;

    public static ModelView From(ModelStatus m, string module)
    {
        var untouched = m.State == ModelState.Pending && m.Files.All(f => f.State == ModelState.Pending && f.BytesDone == 0);
        var state = m.State switch
        {
            ModelState.Pending when untouched => ModelViewState.None,
            ModelState.Pending or ModelState.Downloading => ModelViewState.Downloading,
            ModelState.Verifying => ModelViewState.Verifying,
            ModelState.Ready => ModelViewState.Ready,
            _ => ModelViewState.Failed,
        };
        return new ModelView(
            m.EngineId,
            m.ModelId,
            module,
            m.LicenseId,
            m.LicenseUrl,
            m.LicenseAccepted,
            state,
            m.TotalBytes,
            m.State == ModelState.Ready ? m.TotalBytes : m.Files.Sum(f => f.BytesDone),
            m.Files.FirstOrDefault(f => f.Error is not null)?.Error,
            m.Repo,
            m.Revision,
            m.Files);
    }
}

public sealed record DiskView(string ModelsDir, long UsedBytes, long FreeBytes, long TotalBytes);

public sealed record ModelsView(IReadOnlyList<ModelView> Items, DiskView Disk);

public sealed record SelftestResult(bool Ok, string Detail);
