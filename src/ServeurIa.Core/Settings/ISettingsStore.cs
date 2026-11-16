namespace ServeurIa.Core.Settings;

/// <summary>Typed JSON key/value settings (modules, profiles, active profile).</summary>
public interface ISettingsStore
{
    Task<T?> GetAsync<T>(string key, CancellationToken ct);

    Task SetAsync<T>(string key, T value, CancellationToken ct);
}
