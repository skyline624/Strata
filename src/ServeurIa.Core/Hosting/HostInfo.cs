namespace ServeurIa.Core.Hosting;

/// <summary>One graphics card of the host. <see cref="ComputeCapability"/> looks like "8.6".</summary>
public sealed record GpuInfo(
    int Index,
    string Uuid,
    string Name,
    int VramTotalMib,
    int VramUsedMib,
    int TemperatureC,
    string ComputeCapability);

public sealed record HostInfo(
    string OsDescription,
    bool IsWsl,
    int CpuCores,
    long RamTotalMib,
    long RamAvailableMib,
    IReadOnlyList<GpuInfo> Gpus);
