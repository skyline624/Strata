using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Infrastructure.Scheduling;

public sealed record SchedulerTimings
{
    /// <summary>Grace given to an engine that is evicted.</summary>
    public TimeSpan StopGrace { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>While requests wait, the situation is re-read this often (VRAM, RAM and temperature change by themselves).</summary>
    public TimeSpan Tick { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>Past this wait (from arrival), a request no longer lets requests that reuse the engine it would unload go first.</summary>
    public TimeSpan AffinityMaxWait { get; init; } = TimeSpan.FromMinutes(2);
}

/// <summary>
/// The arbiter of the cards (ADR 0001). One loop owns all state and reads commands from a channel, so there are
/// no locks and the outcome only depends on the order of events. Placement itself is <see cref="PlacementPlanner"/>.
/// </summary>
public sealed class Scheduler : IScheduler, IAsyncDisposable
{
    public const string MaxTemperatureKey = "maxTemperatureC";
    public const int DefaultMaxTemperatureC = 85;

    private readonly IEngineCatalog _catalog;
    private readonly IEngineSupervisor _supervisor;
    private readonly IHostProbe _probe;
    private readonly IProfileService _profiles;
    private readonly ISettingsStore _settings;
    private readonly ILogger<Scheduler> _logger;
    private readonly TimeProvider _time;
    private readonly SchedulerTimings _timings;
    private readonly IEngineStandby _standby;
    private readonly Channel<Command> _commands = Channel.CreateUnbounded<Command>(new UnboundedChannelOptions { SingleReader = true });
    private readonly ConcurrentDictionary<Guid, Channel<SchedulerSnapshot>> _subscribers = new();
    private readonly Task _loop;
    private readonly ITimer _tick;
    private readonly Action<EngineEvent> _onEngineEvent;
    private readonly Action _onProfileChanged;

    // Loop-owned state.
    private readonly List<Pending> _queue = [];
    private readonly List<Pending> _awaitingReady = [];
    private readonly Dictionary<Guid, Managed> _instances = [];
    private readonly List<TaskCompletionSource> _drainWaiters = [];
    private HostInfo? _lastHost;
    private volatile SchedulerSnapshot _snapshot;
    private int _waiting;
    private volatile bool _idleWatch;

    public Scheduler(
        IEngineCatalog catalog,
        IEngineSupervisor supervisor,
        IHostProbe probe,
        IProfileService profiles,
        ISettingsStore settings,
        ILogger<Scheduler> logger,
        TimeProvider time,
        SchedulerTimings? timings = null,
        IEngineStandby? standby = null)
    {
        _catalog = catalog;
        _supervisor = supervisor;
        _probe = probe;
        _profiles = profiles;
        _settings = settings;
        _logger = logger;
        _time = time;
        _snapshot = new(_time.GetUtcNow(), "", [], [], []);
        _timings = timings ?? new SchedulerTimings();
        _standby = standby ?? new UnixEngineStandby();
        _onEngineEvent = e => _commands.Writer.TryWrite(new EngineEventCommand(e));
        _onProfileChanged = () => _commands.Writer.TryWrite(new Reevaluate());
        _supervisor.Events += _onEngineEvent;
        _profiles.ActiveChanged += _onProfileChanged;
        _tick = _time.CreateTimer(
            _ =>
            {
                if (Volatile.Read(ref _waiting) > 0 || _idleWatch)
                {
                    _commands.Writer.TryWrite(new Reevaluate());
                }
            },
            null,
            _timings.Tick,
            _timings.Tick);
        _loop = Task.Run(RunAsync);
        _commands.Writer.TryWrite(new Reevaluate());
    }

    public SchedulerSnapshot Snapshot => _snapshot;

    public async Task<Lease> AcquireAsync(WorkRequest request, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var pending = new Pending(request, _time.GetUtcNow());
        await using var registration = ct.Register(
            static state =>
            {
                var (self, p, token) = ((Scheduler, Pending, CancellationToken))state!;
                p.Lease.TrySetCanceled(token);
                self._commands.Writer.TryWrite(new Cancel(p.Request.Id));
            },
            (this, pending, ct));
        ObjectDisposedException.ThrowIf(!_commands.Writer.TryWrite(new Enqueue(pending)), this);
        return await pending.Lease.Task;
    }

    public async IAsyncEnumerable<SchedulerSnapshot> SubscribeAsync([EnumeratorCancellation] CancellationToken ct)
    {
        var id = Guid.NewGuid();
        var channel = Channel.CreateBounded<SchedulerSnapshot>(new BoundedChannelOptions(1)
        {
            FullMode = BoundedChannelFullMode.DropOldest,
            SingleReader = true,
        });
        channel.Writer.TryWrite(_snapshot);
        _subscribers[id] = channel;
        try
        {
            await foreach (var snapshot in channel.Reader.ReadAllAsync(ct))
            {
                yield return snapshot;
            }
        }
        finally
        {
            _subscribers.TryRemove(id, out _);
        }
    }

    public Task DrainDisallowedAsync(CancellationToken ct)
    {
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        ObjectDisposedException.ThrowIf(!_commands.Writer.TryWrite(new Drain(done)), this);
        return done.Task.WaitAsync(ct);
    }

    public Task<StopOutcome> StopInstanceAsync(Guid instanceId, CancellationToken ct)
    {
        var done = new TaskCompletionSource<StopOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
        ObjectDisposedException.ThrowIf(!_commands.Writer.TryWrite(new StopInstance(instanceId, done)), this);
        return done.Task.WaitAsync(ct);
    }

    public async ValueTask DisposeAsync()
    {
        _supervisor.Events -= _onEngineEvent;
        _profiles.ActiveChanged -= _onProfileChanged;
        await _tick.DisposeAsync();
        _commands.Writer.TryComplete();
        await _loop;
        foreach (var subscriber in _subscribers.Values)
        {
            subscriber.Writer.TryComplete();
        }
    }

    private async Task RunAsync()
    {
        var reader = _commands.Reader;
        while (await reader.WaitToReadAsync())
        {
            while (reader.TryRead(out var command))
            {
                Apply(command);
            }

            try
            {
                await EvaluateAsync();
            }
            catch (Exception e)
            {
                _logger.LogError(e, "scheduler evaluation failed");
            }
        }

        foreach (var pending in _queue.Concat(_awaitingReady))
        {
            pending.Lease.TrySetException(new ObjectDisposedException(nameof(Scheduler)));
        }

        foreach (var waiter in _drainWaiters)
        {
            waiter.TrySetCanceled();
        }
    }

    private void Apply(Command command)
    {
        switch (command)
        {
            case Enqueue e:
                _queue.Add(e.Pending);
                break;
            case Cancel c:
                CancelRequest(c.RequestId);
                break;
            case Release r:
                if (_instances.TryGetValue(r.InstanceId, out var released))
                {
                    released.Leases--;
                    released.LastUsed = _time.GetUtcNow();
                }

                break;
            case StopInstance stop:
                stop.Done.TrySetResult(StopManually(stop.InstanceId));
                break;
            case Drain d:
                _drainWaiters.Add(d.Done);
                break;
            case EngineEventCommand ev:
                OnEngineEvent(ev.Event);
                break;
            case StandbyResult result:
                OnStandbyResult(result);
                break;
            case Reevaluate:
                break;
        }
    }

    private StopOutcome StopManually(Guid instanceId)
    {
        if (!_instances.TryGetValue(instanceId, out var m))
        {
            return StopOutcome.NotFound;
        }

        if (m.Leases > 0)
        {
            return StopOutcome.InUse;
        }

        Evict(m, StopReason.Manual);
        return StopOutcome.Stopping;
    }

    private void CancelRequest(Guid requestId)
    {
        if (_queue.FirstOrDefault(p => p.Request.Id == requestId) is { } queued)
        {
            _queue.Remove(queued);
            queued.Lease.TrySetCanceled();
        }
        else if (_awaitingReady.FirstOrDefault(p => p.Request.Id == requestId) is { } waiting)
        {
            _awaitingReady.Remove(waiting);
            Unclaim(waiting);
            waiting.Lease.TrySetCanceled();
        }
    }

    private void Unclaim(Pending pending)
    {
        if (pending.InstanceId is { } id && _instances.TryGetValue(id, out var m))
        {
            m.Leases--;
        }
    }

    private void OnEngineEvent(EngineEvent e)
    {
        if (!_instances.TryGetValue(e.Instance.Id, out var m))
        {
            return;
        }

        switch (e.Kind)
        {
            case EngineEventKind.Ready:
                foreach (var pending in _awaitingReady.Where(p => p.InstanceId == m.Instance.Id).ToList())
                {
                    _awaitingReady.Remove(pending);
                    Grant(pending, m);
                }

                break;
            case EngineEventKind.Exited or EngineEventKind.Failed:
                _instances.Remove(m.Instance.Id);
                foreach (var pending in _awaitingReady.Where(p => p.InstanceId == m.Instance.Id).ToList())
                {
                    _awaitingReady.Remove(pending);
                    pending.Lease.TrySetException(new EngineStartException(m.Instance.FailureReason ?? $"engine {m.Instance.EngineId} stopped before it was ready"));
                }

                break;
        }
    }

    private void Grant(Pending pending, Managed m)
    {
        var lease = new Lease(
            pending.Request.Id,
            m.Instance,
            m.Instance.GpuIndexes,
            _ =>
            {
                _commands.Writer.TryWrite(new Release(m.Instance.Id));
                return ValueTask.CompletedTask;
            });
        if (pending.Lease.TrySetResult(lease))
        {
            m.LastUsed = _time.GetUtcNow();
        }
        else
        {
            // The caller gave up at the same moment.
            m.Leases--;
        }
    }

    private async Task EvaluateAsync()
    {
        HostInfo host;
        try
        {
            host = _lastHost = await _probe.ProbeAsync(CancellationToken.None);
        }
        catch (Exception e)
        {
            _logger.LogWarning(e, "host probe failed");
            if (_lastHost is null)
            {
                return;
            }

            host = _lastHost;
        }

        var profile = await _profiles.GetActiveAsync(CancellationToken.None);
        var maxTemperature = await _settings.GetAsync<int?>(MaxTemperatureKey, CancellationToken.None) ?? DefaultMaxTemperatureC;

        _queue.RemoveAll(p => p.Lease.Task.IsCompleted); // cancelled by the caller; the Cancel command is on its way
        var idleTimeoutSeconds = Math.Max(0, await _settings.GetAsync<int?>(IdlePolicy.SettingKey, CancellationToken.None) ?? IdlePolicy.DefaultTimeoutSeconds);
        EvictDisallowed(profile);
        while (_queue.Count > 0 && await PlaceNextAsync(host, profile, maxTemperature))
        {
        }

        // After the placements: a request that can reuse an idle engine takes it before the timeout unloads it.
        UnloadIdle(idleTimeoutSeconds);

        var state = BuildState(host, profile, maxTemperature);
        foreach (var (request, plan) in PlacementPlanner.Evaluate(state, [.. _queue.Select(p => p.Request)]))
        {
            _queue.First(p => p.Request.Id == request.Id).WaitReason = (plan as WaitPlan)?.Reason;
        }

        Volatile.Write(ref _waiting, _queue.Count + _awaitingReady.Count + _drainWaiters.Count);
        if (_drainWaiters.Count > 0 && !_instances.Values.Any(m => !profile.AllowsAll(m.Instance.EngineId, m.Instance.GpuIndexes)))
        {
            _drainWaiters.ForEach(w => w.TrySetResult());
            _drainWaiters.Clear();
        }

        _idleWatch = IdlePolicy.Watching(state.Instances, _catalog.All, idleTimeoutSeconds);
        Publish(host, profile, state);
    }

    /// <summary>Applies the plan of the first request that can move. False when none can.</summary>
    private async Task<bool> PlaceNextAsync(HostInfo host, Profile profile, int maxTemperature)
    {
        var state = BuildState(host, profile, maxTemperature);
        var now = _time.GetUtcNow();
        var waitedTooLong = _queue.Where(p => now - p.EnqueuedAt >= _timings.AffinityMaxWait).Select(p => p.Request.Id).ToHashSet();
        if (PlacementPlanner.Next(state, [.. _queue.Select(p => p.Request)], waitedTooLong) is not { } next)
        {
            return false;
        }

        var (request, plan) = next;
        var pending = _queue.First(p => p.Request.Id == request.Id);
        switch (plan)
        {
            case RejectPlan reject:
                _queue.Remove(pending);
                pending.Lease.TrySetException(new SchedulerRejectedException(reject.Reason));
                break;
            case ReusePlan reuse:
                _queue.Remove(pending);
                Claim(pending, _instances[reuse.InstanceId]);
                break;
            case StartPlan { Evict.Count: > 0 } start:
                // Keep the request queued until actual VRAM has been released.
                var ramForStandby = host.RamAvailableMib - start.Engine.Requirements.HostRamMib;
                foreach (var id in start.Evict)
                {
                    var victim = _instances[id];
                    if (victim.MemoryState is null && victim.Instance.State == InstanceState.Ready
                        && victim.Leases == 0 && victim.Instance.GpuIndexes.Count > 0
                        && _catalog.Find(victim.Instance.EngineId)?.Requirements.SupportsStandby == true
                        && ramForStandby >= victim.HostRamMib)
                    {
                        ramForStandby -= victim.HostRamMib;
                        ChangeStandby(victim, sleeping: true);
                    }
                    else
                    {
                        Evict(victim, StopReason.Eviction);
                    }
                }

                break;
            case StartPlan { ResumeId: { } resume }:
                _queue.Remove(pending);
                var waking = _instances[resume];
                ChangeStandby(waking, sleeping: false);
                Claim(pending, waking);
                break;
            case StartPlan start:
                _queue.Remove(pending);
                await StartEngineAsync(pending, start, profile);
                break;
        }

        return true;
    }

    private void Claim(Pending pending, Managed m)
    {
        m.Leases++;
        pending.InstanceId = m.Instance.Id;
        if (m.MemoryState is null && m.Instance.State == InstanceState.Ready)
        {
            Grant(pending, m);
        }
        else
        {
            _awaitingReady.Add(pending);
        }
    }

    private async Task StartEngineAsync(Pending pending, StartPlan start, Profile profile)
    {
        try
        {
            var instance = await _supervisor.StartAsync(start.Engine.Id, profile.EngineArgsProfile, start.GpuIndexes, CancellationToken.None, pending.Request.ModelId);
            var requirements = start.Engine.Requirements;
            var managed = new Managed(
                instance,
                pending.Request.ModelId,
                pending.Request.EstimatedVramMib ?? requirements.VramMibPerGpu,
                requirements.HostRamMib,
                requirements.MaxConcurrency,
                requirements.StandbyResidentVramMibPerGpu,
                _time.GetUtcNow());
            _instances[instance.Id] = managed;
            Claim(pending, managed);
        }
        catch (Exception e)
        {
            _logger.LogWarning(e, "cannot start engine {Engine}", start.Engine.Id);
            pending.Lease.TrySetException(e);
        }
    }

    private void ChangeStandby(Managed m, bool sleeping)
    {
        m.MemoryState = sleeping ? InstanceState.Suspending : InstanceState.Resuming;
        _ = Task.Run(async () =>
        {
            var ok = false;
            try
            {
                await _standby.SetSleepingAsync(m.Instance, sleeping);
                ok = true;
            }
            catch (Exception e)
            {
                _logger.LogWarning(e, "engine {Engine} standby transition failed; falling back to restart", m.Instance.EngineId);
            }
            _commands.Writer.TryWrite(new StandbyResult(m.Instance.Id, sleeping, ok));
        });
    }

    private void OnStandbyResult(StandbyResult result)
    {
        if (!_instances.TryGetValue(result.InstanceId, out var m) || m.StopReason is not null)
        {
            return;
        }

        if (result.Success)
        {
            m.MemoryState = result.Sleeping ? InstanceState.Sleeping : null;
            _logger.LogInformation("engine {Engine} ({Instance}) {Status}", m.Instance.EngineId, m.Instance.Id,
                result.Sleeping ? "sleeping in RAM" : "resumed from RAM");
        }

        if (!result.Sleeping)
        {
            foreach (var pending in _awaitingReady.Where(p => p.InstanceId == m.Instance.Id).ToList())
            {
                _awaitingReady.Remove(pending);
                if (result.Success)
                {
                    Grant(pending, m);
                }
                else
                {
                    Unclaim(pending);
                    pending.InstanceId = null;
                    _queue.Add(pending);
                }
            }
        }

        if (!result.Success)
        {
            Evict(m, StopReason.Eviction);
        }
    }

    private void Evict(Managed m, StopReason reason)
    {
        if (m.StopReason is not null)
        {
            return;
        }

        m.StopReason = reason;
        _logger.LogInformation("stopping engine {Engine} ({Instance}): {Reason}", m.Instance.EngineId, m.Instance.Id, reason);
        _ = Task.Run(async () =>
        {
            try
            {
                await _supervisor.StopAsync(m.Instance, _timings.StopGrace);
            }
            catch (Exception e)
            {
                _logger.LogWarning(e, "stopping engine {Engine} failed", m.Instance.EngineId);
            }
        });
    }

    /// <summary>The profile forbids a card an idle engine sits on: stop it. Leased ones stop after their last lease.</summary>
    private void EvictDisallowed(Profile profile)
    {
        foreach (var m in _instances.Values.Where(m => m.Leases == 0 && !profile.AllowsAll(m.Instance.EngineId, m.Instance.GpuIndexes)).ToList())
        {
            Evict(m, StopReason.Eviction);
        }
    }

    private void UnloadIdle(int defaultTimeoutSeconds)
    {
        foreach (var id in IdlePolicy.Expired([.. _instances.Values.Select(ToPlaced)], _catalog.All, _time.GetUtcNow(), defaultTimeoutSeconds))
        {
            Evict(_instances[id], StopReason.Idle);
        }
    }

    private PlacementState BuildState(HostInfo host, Profile profile, int maxTemperature) =>
        new(_catalog.All, host, [.. _instances.Values.Select(ToPlaced)], profile, maxTemperature);

    private static PlacedInstance ToPlaced(Managed m) =>
        new(
            m.Instance.Id,
            m.Instance.EngineId,
            m.ModelId,
            m.StopReason is not null ? InstanceState.Stopping : m.MemoryState ?? m.Instance.State,
            m.Instance.GpuIndexes,
            m.MemoryState == InstanceState.Sleeping ? m.StandbyResidentVramMibPerGpu : m.VramMibPerGpu,
            m.HostRamMib,
            m.Leases,
            m.MaxConcurrency,
            m.LastUsed,
            m.Instance.ProcessId,
            m.StopReason);

    private void Publish(HostInfo host, Profile profile, PlacementState state)
    {
        var gpus = host.Gpus.Select(g =>
        {
            var owners = state.Instances.Where(i => i.State != InstanceState.Sleeping && i.Gpus.Contains(g.Index)).ToList();
            var reserved = owners.Sum(i => i.VramMibPerGpu);
            return new GpuView(g.Index, g.Name, g.VramTotalMib, g.VramTotalMib - Math.Max(g.VramUsedMib, reserved), g.TemperatureC, [.. owners.Select(i => i.Id)]);
        });
        var queue = _queue.Select(p => new QueueEntry(
            p.Request.Id,
            p.Request.Module,
            p.Request.EngineId,
            p.Request.ModelId,
            p.Request.Priority,
            p.Request.AccountId,
            p.EnqueuedAt,
            p.WaitReason));
        var snapshot = new SchedulerSnapshot(_time.GetUtcNow(), profile.Name, [.. queue], state.Instances, [.. gpus]);
        _snapshot = snapshot;
        foreach (var subscriber in _subscribers.Values)
        {
            subscriber.Writer.TryWrite(snapshot);
        }
    }

    private abstract record Command;

    private sealed record Enqueue(Pending Pending) : Command;

    private sealed record Cancel(Guid RequestId) : Command;

    private sealed record Release(Guid InstanceId) : Command;

    private sealed record StopInstance(Guid InstanceId, TaskCompletionSource<StopOutcome> Done) : Command;

    private sealed record Drain(TaskCompletionSource Done) : Command;

    private sealed record EngineEventCommand(EngineEvent Event) : Command;

    private sealed record StandbyResult(Guid InstanceId, bool Sleeping, bool Success) : Command;

    private sealed record Reevaluate : Command;

    private sealed class Pending(WorkRequest request, DateTimeOffset enqueuedAt)
    {
        public WorkRequest Request { get; } = request;

        public TaskCompletionSource<Lease> Lease { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public DateTimeOffset EnqueuedAt { get; } = enqueuedAt;

        public string? WaitReason { get; set; }

        public Guid? InstanceId { get; set; }
    }

    private sealed class Managed(EngineInstance instance, string? modelId, int vramMibPerGpu, int hostRamMib, int maxConcurrency, int standbyVramMibPerGpu, DateTimeOffset lastUsed)
    {
        public EngineInstance Instance { get; } = instance;

        public string? ModelId { get; } = modelId;

        public int VramMibPerGpu { get; } = vramMibPerGpu;

        public int HostRamMib { get; } = hostRamMib;

        public int StandbyResidentVramMibPerGpu { get; } = standbyVramMibPerGpu;

        public int MaxConcurrency { get; } = maxConcurrency;

        public int Leases { get; set; }

        public DateTimeOffset LastUsed { get; set; } = lastUsed;

        public StopReason? StopReason { get; set; }

        public InstanceState? MemoryState { get; set; }
    }
}
