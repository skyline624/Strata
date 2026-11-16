using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;

namespace ServeurIa.Infrastructure.Engines;

public sealed record ManifestProblem(string Path, IReadOnlyList<string> Errors);

/// <summary>Scans <c>EnginesDir</c> once for <c>engine.yaml</c>; invalid manifests are logged and skipped, never fatal.</summary>
public sealed class DirectoryEngineCatalog : IEngineCatalog
{
    private static readonly HashSet<string> SkippedDirs = new(StringComparer.OrdinalIgnoreCase)
    {
        "bin", "obj", "node_modules", ".git", ".venv", "__pycache__",
    };

    private readonly Lazy<(IReadOnlyList<EngineManifest> Manifests, IReadOnlyList<ManifestProblem> Problems)> _scan;

    public DirectoryEngineCatalog(IOptions<BrainOptions> options, ILogger<DirectoryEngineCatalog> logger)
        : this(options.Value.EnginesDir, logger)
    {
    }

    public DirectoryEngineCatalog(string? enginesDir, ILogger logger) =>
        _scan = new Lazy<(IReadOnlyList<EngineManifest>, IReadOnlyList<ManifestProblem>)>(() => Scan(enginesDir, logger));

    public IReadOnlyList<EngineManifest> All => _scan.Value.Manifests;

    public IReadOnlyList<ManifestProblem> Problems => _scan.Value.Problems;

    /// <summary>One line per invalid or duplicate manifest.</summary>
    public IReadOnlyList<string> Errors => [.. Problems.Select(p => $"{p.Path}: {string.Join("; ", p.Errors)}")];

    public EngineManifest? Find(string id) => All.FirstOrDefault(m => m.Id == id);

    private static (IReadOnlyList<EngineManifest>, IReadOnlyList<ManifestProblem>) Scan(string? root, ILogger logger)
    {
        var manifests = new List<EngineManifest>();
        var problems = new List<ManifestProblem>();
        foreach (var file in FindManifests(root))
        {
            var result = ManifestLoader.LoadFile(file);
            if (result.Manifest is null)
            {
                problems.Add(new ManifestProblem(file, result.Errors));
            }
            else if (manifests.Any(m => m.Id == result.Manifest.Id))
            {
                problems.Add(new ManifestProblem(file, [$"duplicate engine id '{result.Manifest.Id}'"]));
            }
            else
            {
                manifests.Add(result.Manifest with { EngineDir = Path.GetDirectoryName(Path.GetFullPath(file))! });
            }
        }

        foreach (var p in problems)
        {
            logger.LogWarning("Invalid engine manifest {Path}: {Errors}", p.Path, string.Join("; ", p.Errors));
        }

        return (manifests, problems);
    }

    private static IEnumerable<string> FindManifests(string? dir)
    {
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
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
