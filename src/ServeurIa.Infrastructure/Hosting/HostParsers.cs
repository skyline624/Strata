using System.Globalization;
using ServeurIa.Core.Hosting;

namespace ServeurIa.Infrastructure.Hosting;

/// <summary>Parses <c>nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,temperature.gpu,compute_cap --format=csv,noheader,nounits</c>.</summary>
public static class NvidiaSmiParser
{
    public const string Arguments = "--query-gpu=index,uuid,name,memory.total,memory.used,temperature.gpu,compute_cap --format=csv,noheader,nounits";

    public static IReadOnlyList<GpuInfo> Parse(string output)
    {
        var gpus = new List<GpuInfo>();
        foreach (var line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var f = line.Split(',', StringSplitOptions.TrimEntries);
            // index, uuid, <name, which may hold a comma>, total, used, temperature, cc
            if (f.Length < 7 || !int.TryParse(f[0], NumberStyles.None, CultureInfo.InvariantCulture, out var index))
            {
                continue;
            }

            gpus.Add(new GpuInfo(
                index,
                f[1],
                string.Join(", ", f[2..^4]),
                Number(f[^4]),
                Number(f[^3]),
                Number(f[^2]),
                f[^1].StartsWith('[') ? "" : f[^1]));
        }

        return gpus;
    }

    // "[N/A]" and friends count as 0.
    private static int Number(string s) => int.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out var n) ? n : 0;
}

public static class MemInfoParser
{
    /// <summary>Total and available memory in MiB from the text of <c>/proc/meminfo</c>.</summary>
    public static (long TotalMib, long AvailableMib) Parse(string text)
    {
        var kb = new Dictionary<string, long>();
        foreach (var line in text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var parts = line.Split(':', 2);
            var digits = parts.Length == 2 ? parts[1].Replace("kB", "", StringComparison.Ordinal).Trim() : "";
            if (long.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out var value))
            {
                kb[parts[0]] = value;
            }
        }

        var available = kb.TryGetValue("MemAvailable", out var a)
            ? a
            : kb.GetValueOrDefault("MemFree") + kb.GetValueOrDefault("Buffers") + kb.GetValueOrDefault("Cached");
        return (kb.GetValueOrDefault("MemTotal") / 1024, available / 1024);
    }

    /// <summary>WSL2 kernels say "microsoft" in <c>/proc/version</c>.</summary>
    public static bool IsWsl(string procVersion) => procVersion.Contains("microsoft", StringComparison.OrdinalIgnoreCase);
}
