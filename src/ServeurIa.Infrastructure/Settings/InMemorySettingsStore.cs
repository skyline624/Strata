using System.Collections.Concurrent;
using System.Text.Json;
using ServeurIa.Core.Settings;

namespace ServeurIa.Infrastructure.Settings;

/// <summary>Settings kept in memory as JSON, like the database store would. For tests and demos.</summary>
public sealed class InMemorySettingsStore : ISettingsStore
{
    private readonly ConcurrentDictionary<string, string> _values = new();

    public Task<T?> GetAsync<T>(string key, CancellationToken ct) =>
        Task.FromResult(_values.TryGetValue(key, out var json) ? JsonSerializer.Deserialize<T>(json) : default);

    public Task SetAsync<T>(string key, T value, CancellationToken ct)
    {
        _values[key] = JsonSerializer.Serialize(value);
        return Task.CompletedTask;
    }
}
