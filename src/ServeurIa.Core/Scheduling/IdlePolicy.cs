using ServeurIa.Core.Engines;

namespace ServeurIa.Core.Scheduling;

/// <summary>
/// When an engine nobody uses is unloaded to free the cards. Pure: the scheduler gives the clock and the setting.
/// The timeout comes from the engine's manifest (<c>requirements.idleTimeoutSeconds</c>) or else the setting; 0 means never.
/// </summary>
public static class IdlePolicy
{
    public const string SettingKey = "idleTimeoutSeconds";
    public const int DefaultTimeoutSeconds = 15 * 60;
    public const int MaxTimeoutSeconds = 7 * 24 * 3600;

    /// <summary>Instances to unload at <paramref name="now"/>: ready, no lease (none pending either), idle for longer than their timeout.</summary>
    public static IReadOnlyList<Guid> Expired(IReadOnlyList<PlacedInstance> instances, IReadOnlyList<EngineManifest> catalog, DateTimeOffset now, int defaultTimeoutSeconds) =>
        [.. instances.Where(i => TimeoutOf(i, catalog, defaultTimeoutSeconds) is { } timeout && now - i.LastUsedAt > timeout).Select(i => i.Id)];

    /// <summary>True while some instance could expire later: the scheduler keeps its clock ticking for it.</summary>
    public static bool Watching(IReadOnlyList<PlacedInstance> instances, IReadOnlyList<EngineManifest> catalog, int defaultTimeoutSeconds) =>
        instances.Any(i => TimeoutOf(i, catalog, defaultTimeoutSeconds) is not null);

    /// <summary>Null when the instance cannot be unloaded for idleness (in use, not ready, or timeout 0).</summary>
    private static TimeSpan? TimeoutOf(PlacedInstance i, IReadOnlyList<EngineManifest> catalog, int defaultTimeoutSeconds)
    {
        if (i.State != InstanceState.Ready || i.Leases > 0)
        {
            return null;
        }

        var seconds = catalog.FirstOrDefault(e => e.Id == i.EngineId)?.Requirements.IdleTimeoutSeconds ?? defaultTimeoutSeconds;
        return seconds > 0 ? TimeSpan.FromSeconds(seconds) : null;
    }
}
