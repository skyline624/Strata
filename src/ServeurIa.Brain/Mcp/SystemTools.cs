using System.ComponentModel;
using Microsoft.AspNetCore.Authorization;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Brain.Endpoints;
using ServeurIa.Core.Access;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Mcp;

public sealed record ProfileList([property: Description("The usage modes of the host. 'Active' marks the one in force.")] IReadOnlyList<ProfileView> Profiles);

public sealed record EngineStopping([property: Description("The engine instance being stopped.")] Guid InstanceId);

public sealed record ProfileSwitched([property: Description("Name of the profile now in force.")] string Active);

/// <summary>The host: what the scheduler is doing, and the profile that decides which engines may use which card.</summary>
[McpServerToolType]
public sealed class SystemTools(
    IScheduler scheduler,
    IEngineSupervisor supervisor,
    IProfileService profiles,
    ProfileActivator activator,
    BrainDbContext db,
    ICurrentAccount current,
    TimeProvider time)
{
    [McpServerTool(Name = "scheduler_status", Title = "Scheduler status", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Show what the GPUs are doing: the active profile, the requests waiting for an engine, the engines running (state, cards, active requests) and each card's memory and temperature.")]
    public SchedulerView SchedulerStatus()
    {
        var view = SchedulerView.From(scheduler.Snapshot, supervisor);
        // Engine logs are for the console's admins.
        return view with { Instances = [.. view.Instances.Select(i => i with { LogTail = [] })] };
    }

    [McpServerTool(Name = "list_profiles", Title = "List profiles", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the host profiles (for example 'normal' or 'gaming'). A profile says which engines may use which GPU.")]
    public Task<ProfileList> ListProfiles(CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var active = (await profiles.GetActiveAsync(ct)).Name;
            return new ProfileList([.. (await profiles.ListAsync(ct)).Select(p => ProfileView.From(p, active))]);
        });

    [McpServerTool(Name = "switch_profile", Title = "Switch profile", Destructive = false, Idempotent = true, OpenWorld = false, UseStructuredContent = true)]
    [Authorize(Policy = Scopes.PolicyPrefix + Scopes.Admin)]
    [Description("Make another profile the active one. Engines the new profile forbids are stopped once their running requests finish, so this can take a while. Needs the admin scope on an admin account.")]
    public Task<ProfileSwitched> SwitchProfile(
        [Description("Name of an existing profile, as listed by list_profiles.")] string name,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            await activator.ActivateAsync(name, ct);
            return new ProfileSwitched(name);
        });

    [McpServerTool(Name = "stop_engine", Title = "Stop engine", Destructive = false, Idempotent = true, OpenWorld = false, UseStructuredContent = true)]
    [Authorize(Policy = Scopes.PolicyPrefix + Scopes.Admin)]
    [Description("Unload an engine from the GPUs now (it restarts on the next request). Refused while it has running requests: the scheduler never interrupts work. Needs the admin scope on an admin account.")]
    public Task<EngineStopping> StopEngine(
        [Description("Id of an engine instance, as listed by scheduler_status.")] Guid instanceId,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var engineId = scheduler.Snapshot.Instances.FirstOrDefault(i => i.Id == instanceId)?.EngineId;
            switch (await scheduler.StopInstanceAsync(instanceId, ct))
            {
                case StopOutcome.NotFound:
                    throw new KeyNotFoundException($"no running engine instance {instanceId}");
                case StopOutcome.InUse:
                    throw new InvalidOperationException("the engine is in use; it can be stopped when its requests finish");
            }

            db.Audit(time, current.AccountId, "scheduler.stop", $"{engineId} {instanceId}");
            await db.SaveChangesAsync(ct);
            return new EngineStopping(instanceId);
        });
}
