using ServeurIa.Core.Scheduling;

namespace ServeurIa.Core.Profiles;

/// <summary>
/// Switches profile: the new profile applies to every new placement at once, then this waits for running
/// leases of engines that are no longer allowed to finish, and for those engines to stop.
/// </summary>
public sealed class ProfileActivator(IProfileService profiles, IScheduler scheduler)
{
    public async Task ActivateAsync(string name, CancellationToken ct)
    {
        await profiles.SetActiveAsync(name, ct);
        await scheduler.DrainDisallowedAsync(ct);
    }

    /// <summary>Replaces the configuration; a changed active profile drains engines exactly like <see cref="ActivateAsync"/>.</summary>
    public async Task ImportAsync(string yaml, CancellationToken ct)
    {
        await profiles.ImportYamlAsync(yaml, ct);
        await scheduler.DrainDisallowedAsync(ct);
    }
}
