using ServeurIa.Core.Hosting;

namespace ServeurIa.Infrastructure.Hosting;

/// <summary>A host you describe: configurable cards, RAM, VRAM in use and temperature. For tests and demos.</summary>
public sealed class FakeHostProbe : IHostProbe
{
    private readonly Lock _gate = new();
    private HostInfo _info;

    public FakeHostProbe(int gpuCount = 2, int vramMib = 24576, long ramTotalMib = 131072, long ramAvailableMib = 120000)
    {
        _info = new HostInfo(
            "FakeOS",
            false,
            16,
            ramTotalMib,
            ramAvailableMib,
            [.. Enumerable.Range(0, gpuCount).Select(i => new GpuInfo(i, $"GPU-fake-{i}", "NVIDIA GeForce RTX 3090", vramMib, 0, 40, "8.6"))]);
    }

    public HostInfo Info
    {
        get
        {
            lock (_gate)
            {
                return _info;
            }
        }
    }

    public Task<HostInfo> ProbeAsync(CancellationToken ct) => Task.FromResult(Info);

    public void SetGpu(int index, int? vramUsedMib = null, int? temperatureC = null)
    {
        lock (_gate)
        {
            _info = _info with
            {
                Gpus = [.. _info.Gpus.Select(g => g.Index != index ? g : g with
                {
                    VramUsedMib = vramUsedMib ?? g.VramUsedMib,
                    TemperatureC = temperatureC ?? g.TemperatureC,
                })],
            };
        }
    }

    public void SetRamAvailable(long mib)
    {
        lock (_gate)
        {
            _info = _info with { RamAvailableMib = mib };
        }
    }
}
