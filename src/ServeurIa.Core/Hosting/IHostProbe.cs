namespace ServeurIa.Core.Hosting;

/// <summary>Describes the host as it is right now (VRAM used, temperature and free RAM change).</summary>
public interface IHostProbe
{
    Task<HostInfo> ProbeAsync(CancellationToken ct);
}
