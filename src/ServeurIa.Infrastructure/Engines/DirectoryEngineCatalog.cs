using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;

namespace ServeurIa.Infrastructure.Engines;

/// <summary>Scans <c>EnginesDir</c> once for <c>engine.yaml</c>; invalid manifests are logged and skipped.</summary>
public sealed class DirectoryEngineCatalog : IEngineCatalog
{
    private static readonly HashSet<string> SkippedDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        "bin", "obj", "node_modules", ".git", ".venv", "__pycache__",
    };

    private readonly Lazy<(IReadOnlyList<EngineManifest> Manifests, IReadOnlyList<string> Errors)> _scan;

    public DirectoryEngineCatalog(IOptions<BrainOptions> options, ILogger<DirectoryEngineCatalog> logger) =>
        _scan = new Lazy<(IReadOnlyList<EngineManifest>, IReadOnlyList<string>)>(() => Scan(options.Value.EnginesDir!, logger));

    public IReadOnlyList<EngineManifest> All => _scan.Value.Manifests;

    /// <summary>One line per invalid or duplicate manifest.</summary>
    public IReadOnlyList<string> Errors => _scan.Value.Errors;

    public EngineManifest? Find(string id) => All.FirstOrDefault(m => m.Id == id);

    private static (IReadOnlyList<EngineManifest>, IReadOnlyList<string>) Scan(string root, ILogger logger)
    {
        var manifests = new List<EngineManifest>();
        var errors = new List<string>();
        foreach (var file in FindManifests(root))
        {
            var result = ManifestLoader.LoadFile(file);
            if (result.Manifest is null)
            {
                errors.Add($"{file}: {string.Join("; ", result.Errors)}");
            }
            else if (manifests.Any(m => m.Id == result.Manifest.Id))
            {
                errors.Add($"{file}: duplicate engine id '{result.Manifest.Id}'");
            }
            else
            {
                manifests.Add(result.Manifest);
            }
        }

        foreach (var error in errors)
        {
            logger.LogWarning("Invalid engine manifest {Error}", error);
        }

        return (manifests, errors);
    }

    private static IEnumerable<string> FindManifests(string dir)
    {
        if (!Directory.Exists(dir))
        {
            yield break;
        }

        var manifest = Path.Combine(dir, "engine.yaml");
        if (File.Exists(manifest))
        {
            yield return manifest;
        }

        foreach (var sub in Directory.EnumerateDirectories(dir).Order(StringComparer.Ordinal))
        {
            if (SkippedDirs.Contains(Path.GetFileName(sub)))
            {
                continue;
            }

            foreach (var found in FindManifests(sub))
            {
                yield return found;
            }
        }
    }
}
