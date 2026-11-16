namespace ServeurIa.Core.Profiles;

/// <summary>
/// Profiles, enabled modules and the YAML export/import of both. Errors: <see cref="ArgumentException"/>
/// (invalid input), <see cref="KeyNotFoundException"/> (unknown profile), <see cref="InvalidOperationException"/> (conflict).
/// </summary>
public interface IProfileService
{
    /// <summary>Raised after the active profile (or its content) changed.</summary>
    event Action? ActiveChanged;

    Task<IReadOnlyList<Profile>> ListAsync(CancellationToken ct);

    Task<Profile?> GetAsync(string name, CancellationToken ct);

    Task<Profile> GetActiveAsync(CancellationToken ct);

    /// <summary>Creates or replaces a profile.</summary>
    Task SaveAsync(Profile profile, CancellationToken ct);

    /// <summary>Removes a profile. The active profile cannot be removed.</summary>
    Task<bool> DeleteAsync(string name, CancellationToken ct);

    /// <summary>Switches the active profile at once. Use <see cref="ProfileActivator"/> to also drain engines.</summary>
    Task SetActiveAsync(string name, CancellationToken ct);

    /// <summary>Enabled module ids, or null when never configured (every module is enabled).</summary>
    Task<IReadOnlyList<string>?> GetEnabledModulesAsync(CancellationToken ct);

    Task SetEnabledModulesAsync(IReadOnlyList<string>? modules, CancellationToken ct);

    Task<string> ExportYamlAsync(CancellationToken ct);

    Task ImportYamlAsync(string yaml, CancellationToken ct);
}
