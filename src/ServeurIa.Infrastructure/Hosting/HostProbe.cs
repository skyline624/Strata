using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Hosting;

namespace ServeurIa.Infrastructure.Hosting;

/// <summary>The real host: NVML for the cards (nvidia-smi if NVML is missing), /proc/meminfo or Win32 for RAM.</summary>
public sealed partial class HostProbe(ILogger<HostProbe> logger) : IHostProbe, IDisposable
{
    private static readonly TimeSpan SmiCacheTtl = TimeSpan.FromMilliseconds(500);
    private readonly SemaphoreSlim _smiGate = new(1, 1);
    private (DateTimeOffset At, IReadOnlyList<GpuInfo> Gpus)? _smiCache;

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    public async Task<HostInfo> ProbeAsync(CancellationToken ct)
    {
        var (total, available) = ReadRam();
        var gpus = Nvml.TryRead() ?? await ReadWithNvidiaSmiAsync(ct);
        return new HostInfo(
            RuntimeInformation.OSDescription,
            OperatingSystem.IsLinux() && SafeRead("/proc/version") is { } v && MemInfoParser.IsWsl(v),
            Environment.ProcessorCount,
            total,
            available,
            gpus);
    }

    public void Dispose() => _smiGate.Dispose();

    private static (long TotalMib, long AvailableMib) ReadRam()
    {
        if (OperatingSystem.IsLinux() && SafeRead("/proc/meminfo") is { } meminfo)
        {
            return MemInfoParser.Parse(meminfo);
        }

        if (OperatingSystem.IsWindows())
        {
            var status = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
            if (GlobalMemoryStatusEx(ref status))
            {
                return ((long)(status.TotalPhys / (1024 * 1024)), (long)(status.AvailPhys / (1024 * 1024)));
            }
        }

        var gc = GC.GetGCMemoryInfo();
        var totalMib = gc.TotalAvailableMemoryBytes / (1024 * 1024);
        return (totalMib, totalMib);
    }

    private static string? SafeRead(string path)
    {
        try
        {
            return File.ReadAllText(path);
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    private async Task<IReadOnlyList<GpuInfo>> ReadWithNvidiaSmiAsync(CancellationToken ct)
    {
        await _smiGate.WaitAsync(ct);
        try
        {
            if (_smiCache is { } cache && DateTimeOffset.UtcNow - cache.At < SmiCacheTtl)
            {
                return cache.Gpus;
            }

            var gpus = await RunNvidiaSmiAsync(ct);
            _smiCache = (DateTimeOffset.UtcNow, gpus);
            return gpus;
        }
        finally
        {
            _smiGate.Release();
        }
    }

    private async Task<IReadOnlyList<GpuInfo>> RunNvidiaSmiAsync(CancellationToken ct)
    {
        try
        {
            using var process = Process.Start(new ProcessStartInfo("nvidia-smi", NvidiaSmiParser.Arguments)
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            })!;
            var output = await process.StandardOutput.ReadToEndAsync(ct);
            await process.WaitForExitAsync(ct);
            return process.ExitCode == 0 ? NvidiaSmiParser.Parse(output) : [];
        }
        catch (System.ComponentModel.Win32Exception)
        {
            logger.LogDebug("neither NVML nor nvidia-smi is available: no GPU");
            return [];
        }
    }

    [LibraryImport("kernel32.dll", EntryPoint = "GlobalMemoryStatusEx", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);
}
