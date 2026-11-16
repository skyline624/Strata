using Microsoft.Extensions.Logging.Abstractions;
using ServeurIa.Infrastructure.Hosting;

namespace ServeurIa.Tests.Runtime;

/// <summary>Runs only when a real NVIDIA card is there (Skip is set at discovery).</summary>
public sealed class GpuFactAttribute : FactAttribute
{
    public GpuFactAttribute()
    {
        using var probe = new HostProbe(NullLogger<HostProbe>.Instance);
        if (probe.ProbeAsync(CancellationToken.None).GetAwaiter().GetResult().Gpus.Count == 0)
        {
            Skip = "no NVIDIA GPU on this machine";
        }
    }
}

public class HostProbeTests
{
    private const string SmiOutput = """
        0, GPU-11111111-2222-3333-4444-555555555555, NVIDIA GeForce RTX 3090, 24576, 1024, 45, 8.6
        1, GPU-66666666-7777-8888-9999-000000000000, NVIDIA GeForce RTX 3090, 24576, 0, 38, 8.6

        """;

    private const string MemInfo = """
        MemTotal:       131890104 kB
        MemFree:         2000000 kB
        MemAvailable:   98304000 kB
        Buffers:          500000 kB
        Cached:         90000000 kB
        """;

    [Fact]
    public void ParsesNvidiaSmiCsvOfTwoRtx3090()
    {
        var gpus = NvidiaSmiParser.Parse(SmiOutput);

        Assert.Equal(2, gpus.Count);
        Assert.Equal([0, 1], gpus.Select(g => g.Index));
        Assert.All(gpus, g => Assert.Equal("NVIDIA GeForce RTX 3090", g.Name));
        Assert.All(gpus, g => Assert.Equal(24576, g.VramTotalMib));
        Assert.All(gpus, g => Assert.Equal("8.6", g.ComputeCapability));
        Assert.Equal("GPU-11111111-2222-3333-4444-555555555555", gpus[0].Uuid);
        Assert.Equal(1024, gpus[0].VramUsedMib);
        Assert.Equal(45, gpus[0].TemperatureC);
        Assert.Equal(38, gpus[1].TemperatureC);
    }

    [Fact]
    public void NvidiaSmiNotAvailableValuesCountAsZeroAndUnknown()
    {
        var gpus = NvidiaSmiParser.Parse("0, GPU-x, Tesla T4, 15360, 100, [N/A], [N/A]\n");

        var gpu = Assert.Single(gpus);
        Assert.Equal(0, gpu.TemperatureC);
        Assert.Equal("", gpu.ComputeCapability);
    }

    [Fact]
    public void NvidiaSmiErrorTextYieldsNoGpu()
    {
        Assert.Empty(NvidiaSmiParser.Parse("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."));
        Assert.Empty(NvidiaSmiParser.Parse(""));
    }

    [Fact]
    public void ParsesProcMeminfoInMib()
    {
        var (total, available) = MemInfoParser.Parse(MemInfo);

        Assert.Equal(131890104 / 1024, total);
        Assert.Equal(98304000 / 1024, available);
    }

    [Fact]
    public void ProcMeminfoWithoutMemAvailableSumsFreeBuffersAndCache()
    {
        var (_, available) = MemInfoParser.Parse("MemTotal: 2048 kB\nMemFree: 1024 kB\nBuffers: 512 kB\nCached: 512 kB\n");

        Assert.Equal(2, available);
    }

    [Theory]
    [InlineData("Linux version 5.15.153.1-microsoft-standard-WSL2 (root@...)", true)]
    [InlineData("Linux version 6.8.0-45-generic (buildd@lcy02)", false)]
    public void DetectsWsl2FromProcVersion(string procVersion, bool expected) =>
        Assert.Equal(expected, MemInfoParser.IsWsl(procVersion));

    [Fact]
    public async Task FakeHostProbeDescribesAConfigurableHost()
    {
        var probe = new FakeHostProbe(gpuCount: 2, vramMib: 24576);
        probe.SetGpu(1, vramUsedMib: 8000, temperatureC: 90);

        var host = await probe.ProbeAsync(CancellationToken.None);

        Assert.Equal(2, host.Gpus.Count);
        Assert.Equal(0, host.Gpus[0].VramUsedMib);
        Assert.Equal(8000, host.Gpus[1].VramUsedMib);
        Assert.Equal(90, host.Gpus[1].TemperatureC);
    }

    [Fact]
    public async Task RealProbeReportsOsRamAndCores()
    {
        using var probe = new HostProbe(NullLogger<HostProbe>.Instance);

        var host = await probe.ProbeAsync(CancellationToken.None);

        Assert.NotEmpty(host.OsDescription);
        Assert.True(host.CpuCores > 0);
        Assert.True(host.RamTotalMib > 0);
        Assert.InRange(host.RamAvailableMib, 1, host.RamTotalMib);
    }

    [GpuFact]
    [Trait("Category", "Gpu")]
    public async Task RealNvmlReportsTheInstalledCards()
    {
        using var probe = new HostProbe(NullLogger<HostProbe>.Instance);

        var host = await probe.ProbeAsync(CancellationToken.None);

        Assert.NotEmpty(host.Gpus);
        Assert.All(host.Gpus, g =>
        {
            Assert.False(string.IsNullOrWhiteSpace(g.Name));
            Assert.StartsWith("GPU-", g.Uuid, StringComparison.Ordinal);
            Assert.True(g.VramTotalMib > 0);
            Assert.InRange(g.VramUsedMib, 0, g.VramTotalMib);
            Assert.Matches(@"^\d+\.\d+$", g.ComputeCapability);
        });
    }
}
