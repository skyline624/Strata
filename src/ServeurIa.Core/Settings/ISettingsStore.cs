namespace ServeurIa.Core.Settings;

public interface ISettingsStore
{
    Task<T?> GetAsync<T>(string key, CancellationToken ct);

    Task SetAsync<T>(string key, T value, CancellationToken ct);
}
