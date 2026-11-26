using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Profiles;

namespace ServeurIa.Core.Scheduling;

/// <summary>Everything the planner looks at. Pure data: the planner never reads the clock, the disk or a process.</summary>
public sealed record PlacementState(
    IReadOnlyList<EngineManifest> Catalog,
    HostInfo Host,
    IReadOnlyList<PlacedInstance> Instances,
    Profile Profile,
    int MaxTemperatureC = 85);

public abstract record Plan;

/// <summary>Use this instance (it may still be starting).</summary>
public sealed record ReusePlan(Guid InstanceId) : Plan;

/// <summary>Start the engine on these cards, after stopping <see cref="Evict"/> (idle instances) when not empty.</summary>
public sealed record StartPlan(EngineManifest Engine, IReadOnlyList<int> GpuIndexes, IReadOnlyList<Guid> Evict, Guid? ResumeId = null) : Plan;

public sealed record WaitPlan(string Reason) : Plan;

public sealed record RejectPlan(string Reason) : Plan;

/// <summary>Decides where a request runs (ADR 0001): reuse, start, evict idle then start, or wait. No preemption.</summary>
public static class PlacementPlanner
{
    public static Plan Plan(PlacementState state, WorkRequest request)
    {
        var engine = Resolve(state, request);
        if (engine is null)
        {
            return new RejectPlan(request.EngineId is null
                ? $"no engine for module '{request.Module}'"
                : $"unknown engine '{request.EngineId}'");
        }

        var reuse = state.Instances
            .Where(i => i.EngineId == engine.Id
                && i.State is InstanceState.Starting or InstanceState.Ready or InstanceState.Resuming
                && i.Leases < i.MaxConcurrency
                && (request.ModelId is null || i.ModelId is null || i.ModelId == request.ModelId)
                && state.Profile.AllowsAll(engine.Id, i.Gpus))
            .OrderBy(i => i.State == InstanceState.Ready ? 0 : 1)
            .ThenBy(i => i.Leases)
            .ThenByDescending(i => i.LastUsedAt)
            .FirstOrDefault();
        if (reuse is not null)
        {
            return new ReusePlan(reuse.Id);
        }

        var need = Need.For(engine, request);
        if (Impossible(state, need) is { } impossible)
        {
            return new RejectPlan(impossible);
        }

        var sleeping = state.Instances.FirstOrDefault(i => i.EngineId == engine.Id
            && i.State == InstanceState.Sleeping
            && (request.ModelId is null || i.ModelId is null || i.ModelId == request.ModelId)
            && state.Profile.AllowsAll(engine.Id, i.Gpus));

        // Sleeping engines can be stopped for RAM pressure, but the one we intend to wake is never a victim.
        var idle = state.Instances
            .Where(i => i.Id != sleeping?.Id && i.Leases == 0
                && i.State is InstanceState.Starting or InstanceState.Ready or InstanceState.Sleeping)
            .OrderBy(i => i.LastUsedAt)
            .ToList();

        for (var k = 0; k <= idle.Count; k++)
        {
            var evict = idle.Take(k).ToList();
            if (TryPlace(state, need, evict, sleeping) is null)
            {
                continue;
            }

            // Keep only the evictions that matter, most recently used first.
            for (var i = evict.Count - 1; i >= 0; i--)
            {
                var without = evict.Where((_, j) => j != i).ToList();
                if (TryPlace(state, need, without, sleeping) is not null)
                {
                    evict = without;
                }
            }

            return new StartPlan(engine, TryPlace(state, need, evict, sleeping)!, [.. evict.Select(e => e.Id)], sleeping?.Id);
        }

        return new WaitPlan(WhyWait(state, need, idle));
    }

    /// <summary>Plans every queued request, Interactive before Batch, first come first served inside a priority.</summary>
    public static IReadOnlyList<(WorkRequest Request, Plan Plan)> Evaluate(PlacementState state, IReadOnlyList<WorkRequest> queueInArrivalOrder) =>
        [.. queueInArrivalOrder.OrderBy(r => r.Priority).Select(r => (r, Plan(state, r)))];

    /// <summary>
    /// The first request, in queue order, that can move now (anything but Wait); null if all wait.
    /// Affinity: when that request would unload an idle engine that a queued request of the same priority can reuse,
    /// the reuse goes first, so the engine is not unloaded then reloaded. Requests in <paramref name="waitedTooLong"/> are not held back.
    /// </summary>
    public static (WorkRequest Request, Plan Plan)? Next(PlacementState state, IReadOnlyList<WorkRequest> queueInArrivalOrder, IReadOnlySet<Guid>? waitedTooLong = null)
    {
        var plans = Evaluate(state, queueInArrivalOrder);
        // shortcut: a waiting big request does not hold back smaller ones behind it, so it can starve; add reservations if that bites.
        foreach (var (request, plan) in plans)
        {
            if (plan is WaitPlan)
            {
                continue;
            }

            if (plan is StartPlan { Evict.Count: > 0 } start && waitedTooLong?.Contains(request.Id) != true)
            {
                var affine = plans.FirstOrDefault(p => p.Request.Priority == request.Priority && p.Plan is ReusePlan reuse && start.Evict.Contains(reuse.InstanceId));
                if (affine.Request is not null)
                {
                    return affine;
                }
            }

            return (request, plan);
        }

        return null;
    }

    private static EngineManifest? Resolve(PlacementState state, WorkRequest request) =>
        request.EngineId is null
            ? state.Catalog.FirstOrDefault(e => e.Module == request.Module)
            : state.Catalog.FirstOrDefault(e => e.Id == request.EngineId);

    private sealed record Need(EngineManifest Engine, int GpuMin, int VramMib, int HostRamMib, Version? MinCc)
    {
        public static Need For(EngineManifest engine, WorkRequest request)
        {
            var r = engine.Requirements;
            _ = Version.TryParse(r.MinComputeCapability, out var cc);
            return new Need(engine, r.Gpus.Min, request.EstimatedVramMib ?? r.VramMibPerGpu, r.HostRamMib, cc);
        }

        public bool CapabilityOk(GpuInfo gpu) =>
            MinCc is null || !Version.TryParse(gpu.ComputeCapability, out var have) || have >= MinCc;
    }

    private static string? Impossible(PlacementState state, Need need)
    {
        var capable = state.Host.Gpus.Count(g => g.VramTotalMib >= need.VramMib && need.CapabilityOk(g));
        if (capable < need.GpuMin)
        {
            return $"engine '{need.Engine.Id}' needs {need.GpuMin} GPU(s) with {need.VramMib} MiB each (compute capability {need.Engine.Requirements.MinComputeCapability ?? "any"}); the host has {capable}";
        }

        return need.HostRamMib > state.Host.RamTotalMib
            ? $"engine '{need.Engine.Id}' needs {need.HostRamMib} MiB of host RAM; the host has {state.Host.RamTotalMib}"
            : null;
    }

    /// <summary>Cards for the engine once <paramref name="evict"/> are stopped, or null if it does not fit.</summary>
    private static List<int>? TryPlace(PlacementState state, Need need, List<PlacedInstance> evict, PlacedInstance? sleeping)
    {
        var freedRam = evict.Sum(e => (long)e.HostRamMib);
        if (sleeping is null && need.HostRamMib > state.Host.RamAvailableMib + freedRam)
        {
            return null;
        }

        if (sleeping is not null)
        {
            var wakeVram = need.Engine.Requirements.StandbyWakeVramMibPerGpu ?? need.VramMib;
            var available = Candidates(state, need, evict).Where(c => c.FreeMib >= wakeVram).Select(c => c.Index).ToHashSet();
            return sleeping.Gpus.All(available.Contains) ? [.. sleeping.Gpus] : null;
        }

        var requirements = need.Engine.Requirements;
        // Optional GPUs can use spare capacity, never force an eviction just to expand the placement.
        var gpuCount = need.GpuMin == 0 || (requirements.PreferAvailableGpus && evict.Count == 0)
            ? requirements.Gpus.Max
            : need.GpuMin;
        var chosen = Candidates(state, need, evict)
            .Where(c => c.FreeMib >= need.VramMib)
            .OrderByDescending(c => c.FreeMib)
            .ThenBy(c => c.Index)
            .Take(gpuCount)
            .Select(c => c.Index)
            .ToList();
        return chosen.Count < need.GpuMin ? null : chosen;
    }

    private sealed record Candidate(int Index, int FreeMib);

    /// <summary>Cards the profile, the compute capability and the temperature allow, with their free VRAM.</summary>
    private static IEnumerable<Candidate> Candidates(PlacementState state, Need need, List<PlacedInstance> evict)
    {
        foreach (var gpu in Eligible(state, need, applyThermalGuard: true))
        {
            var reservedNow = state.Instances.Where(i => i.Gpus.Contains(gpu.Index)).Sum(i => i.VramMibPerGpu);
            var reservedAfter = state.Instances.Where(i => !evict.Contains(i) && i.Gpus.Contains(gpu.Index)).Sum(i => i.VramMibPerGpu);
            // What the card holds beyond our own reservations (a game, a foreign process).
            var external = Math.Max(0, gpu.VramUsedMib - reservedNow);
            yield return new Candidate(gpu.Index, gpu.VramTotalMib - reservedAfter - external);
        }
    }

    private static IEnumerable<GpuInfo> Eligible(PlacementState state, Need need, bool applyThermalGuard) =>
        state.Host.Gpus.Where(g =>
            state.Profile.Allows(need.Engine.Id, g.Index)
            && need.CapabilityOk(g)
            && (!applyThermalGuard || g.TemperatureC <= state.MaxTemperatureC));

    private static string WhyWait(PlacementState state, Need need, List<PlacedInstance> idle)
    {
        if (need.GpuMin > 0)
        {
            var allowed = Eligible(state, need, applyThermalGuard: false).ToList();
            if (allowed.Count < need.GpuMin)
            {
                return $"profile '{state.Profile.Name}' leaves {allowed.Count} GPU(s) to engine '{need.Engine.Id}', which needs {need.GpuMin}";
            }

            var cool = allowed.Count(g => g.TemperatureC <= state.MaxTemperatureC);
            if (cool < need.GpuMin)
            {
                return $"{allowed.Count - cool} GPU(s) above {state.MaxTemperatureC} C; engine '{need.Engine.Id}' needs {need.GpuMin} cool GPU(s)";
            }
        }

        var evictableRam = idle.Sum(e => (long)e.HostRamMib);
        if (need.HostRamMib > state.Host.RamAvailableMib + evictableRam)
        {
            return $"host RAM: engine '{need.Engine.Id}' needs {need.HostRamMib} MiB, {state.Host.RamAvailableMib} MiB available" +
                (evictableRam > 0 ? $" (+{evictableRam} MiB evictable)" : "");
        }

        var stopping = state.Instances.Where(i => i.State == InstanceState.Stopping).ToList();
        return stopping.Count > 0
            ? $"waiting for {string.Join(", ", stopping.Select(i => i.EngineId))} to stop"
            : $"not enough free VRAM: engine '{need.Engine.Id}' needs {need.VramMib} MiB on {need.GpuMin} GPU(s), the rest is held by engines in use";
    }
}
