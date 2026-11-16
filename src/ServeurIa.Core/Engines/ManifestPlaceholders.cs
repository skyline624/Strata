namespace ServeurIa.Core.Engines;

public static class ManifestPlaceholders
{
    /// <summary>Replaces {engineDir} {modelsDir} {dataDir} {socket} in <paramref name="value"/>.</summary>
    public static string Substitute(string value, string engineDir, string modelsDir, string dataDir, string socket) =>
        value
            .Replace("{engineDir}", engineDir, StringComparison.Ordinal)
            .Replace("{modelsDir}", modelsDir, StringComparison.Ordinal)
            .Replace("{dataDir}", dataDir, StringComparison.Ordinal)
            .Replace("{socket}", socket, StringComparison.Ordinal);
}
