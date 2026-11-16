using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using ServeurIa.Core.Hosting;

namespace ServeurIa.Infrastructure.Hosting;

/// <summary>NVML through P/Invoke (<c>libnvidia-ml.so.1</c> on Linux, <c>nvml.dll</c> on Windows).</summary>
internal static partial class Nvml
{
    private const string Lib = "nvml";
    private const int Success = 0;
    private static readonly Lock Gate = new();
    private static bool _initialized;

    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlMemory
    {
        public ulong Total;
        public ulong Free;
        public ulong Used;
    }

    static Nvml() => NativeLibrary.SetDllImportResolver(typeof(Nvml).Assembly, Resolve);

    /// <summary>The cards NVML reports, or null when NVML is missing or fails (caller falls back to nvidia-smi).</summary>
    public static IReadOnlyList<GpuInfo>? TryRead()
    {
        try
        {
            if (!EnsureInitialized() || nvmlDeviceGetCount_v2(out var count) != Success)
            {
                return null;
            }

            var gpus = new List<GpuInfo>();
            for (uint i = 0; i < count; i++)
            {
                if (nvmlDeviceGetHandleByIndex_v2(i, out var handle) != Success)
                {
                    return null;
                }

                _ = nvmlDeviceGetMemoryInfo(handle, out var memory);
                uint temperature = 0;
                _ = nvmlDeviceGetTemperature(handle, 0, out temperature);
                var major = 0;
                var minor = 0;
                var hasCc = nvmlDeviceGetCudaComputeCapability(handle, out major, out minor) == Success;
                gpus.Add(new GpuInfo(
                    (int)i,
                    Uuid(handle),
                    Name(handle),
                    (int)(memory.Total / (1024 * 1024)),
                    (int)(memory.Used / (1024 * 1024)),
                    (int)temperature,
                    hasCc ? $"{major}.{minor}" : ""));
            }

            return gpus;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            return null;
        }
    }

    private static bool EnsureInitialized()
    {
        lock (Gate)
        {
            // shortcut: NVML is never shut down (it lives as long as the process); fine for a daemon.
            _initialized = _initialized || nvmlInit_v2() == Success;
            return _initialized;
        }
    }

    private static string Name(nint device)
    {
        Span<byte> buffer = stackalloc byte[96];
        return nvmlDeviceGetName(device, buffer, (uint)buffer.Length) == Success ? Decode(buffer) : "";
    }

    private static string Uuid(nint device)
    {
        Span<byte> buffer = stackalloc byte[96];
        return nvmlDeviceGetUUID(device, buffer, (uint)buffer.Length) == Success ? Decode(buffer) : "";
    }

    private static string Decode(ReadOnlySpan<byte> nullTerminated)
    {
        var end = nullTerminated.IndexOf((byte)0);
        return Encoding.UTF8.GetString(end < 0 ? nullTerminated : nullTerminated[..end]);
    }

    private static nint Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (name != Lib)
        {
            return 0;
        }

        string[] candidates = OperatingSystem.IsWindows()
            ? ["nvml.dll", @"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"]
            : ["libnvidia-ml.so.1", "libnvidia-ml.so"];
        foreach (var candidate in candidates)
        {
            if (NativeLibrary.TryLoad(candidate, out var handle))
            {
                return handle;
            }
        }

        return 0;
    }

    [LibraryImport(Lib)]
    private static partial int nvmlInit_v2();

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetCount_v2(out uint count);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetHandleByIndex_v2(uint index, out nint device);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetName(nint device, Span<byte> name, uint length);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetUUID(nint device, Span<byte> uuid, uint length);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetMemoryInfo(nint device, out NvmlMemory memory);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetTemperature(nint device, int sensorType, out uint temperature);

    [LibraryImport(Lib)]
    private static partial int nvmlDeviceGetCudaComputeCapability(nint device, out int major, out int minor);
}
