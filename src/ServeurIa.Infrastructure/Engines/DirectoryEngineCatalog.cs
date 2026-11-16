using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;

namespace ServeurIa.Infrastructure.Engines;

public sealed record ManifestProblem(string Path, IReadOnlyList<string> Errors);

/// <summary>
/// Scans <c>EnginesDir</c> for <c>engine.yaml</c> (installed engines, or the source tree), then <c>ManifestsDir</c> for the
/// manifests that ship with the brain: those only fill the engines not installed yet. Invalid manifests are logged and
/// skipped, never fatal. When several versions of an engine are installed, the highest one is used.
/// </summary>
public sealed class DirectoryEngineCatalog : IEngineCatalog
{
    private readonly string? _enginesDir;
    private readonly string? _bundledDir;
    private readonly ILogger _logger;
    private readonly Lock _gate = new();
    private Scan? _scan;

    public DirectoryEngineCatalog(IOptions<BrainOptions> options, ILogger<DirectoryEngineCatalog> logger)
        : this(options.Value.EnginesDir, logger, options.Value.ManifestsDir)
    {
    }

    public DirectoryEngineCatalog(string? enginesDir, ILogger logger, string? bundledDir = null)
    {
        _enginesDir = enginesDir;
        _bundledDir = bundledDir;
        _logger = logger;
    }

    public IReadOnlyList<EngineManifest> All => Current.Manifests;

    public IReadOnlyList<ManifestProblem> Problems => Current.Problems;

    /// <summary>One line per invalid or duplicate manifest.</summary>
    public IReadOnlyList<string> Errors => [.. Problems.Select(p => $"{p.Path}: {string.Join("; ", p.Errors)}")];

    private Scan Current
    {
        get
        {
            lock (_gate)
            {
                return _scan ??= Load();
            }
        }
    }

    public EngineManifest? Find(string id) => All.FirstOrDefault(m => m.Id == id);

    /// <summary>Scans again, after an engine was installed.</summary>
    public void Reload()
    {
        lock (_gate)
        {
            _scan = null;
        }
    }

    private static bool IsSkipped(string name) =>
        name.StartsWith('.')
        || name is "bin" or "obj" or "node_modules" or "__pycache__";

    private static IEnumerable<string> FindManifests(string? dir)
    {
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir))
        {
            yield break;
        }

        if (File.Exists(Path.Combine(dir, EngineInstaller.InstallingMarker)))
        {
            yield break; // an install that is running or did not finish
        }

        var manifest = Path.Combine(dir, "engine.yaml");
        if (File.Exists(manifest))
        {
            // An engine folder never holds another engine.
            yield return manifest;
            yield break;
        }

        foreach (var sub in Directory.EnumerateDirectories(dir).Order(StringComparer.Ordinal))
        {
            if (IsSkipped(Path.GetFileName(sub)))
            {
                continue;
            }

            foreach (var found in FindManifests(sub))
            {
                yield return found;
            }
        }
    }

    private static bool IsNewer(string candidate, string current) =>
        Version.TryParse(candidate, out var a) && Version.TryParse(current, out var b)
            ? a > b
            : string.CompareOrdinal(candidate, current) > 0;

    private Scan Load()
    {
        var manifests = new List<EngineManifest>();
        var problems = new List<ManifestProblem>();
        foreach (var file in FindManifests(_enginesDir))
        {
            var result = ManifestLoader.LoadFile(file);
            if (result.Manifest is null)
            {
                problems.Add(new ManifestProblem(file, result.Errors));
                continue;
            }

            var manifest = result.Manifest with { EngineDir = Path.GetDirectoryName(Path.GetFullPath(file))! };
            var existing = manifests.FindIndex(m => m.Id == manifest.Id);
            if (existing < 0)
            {
                manifests.Add(manifest);
            }
            else if (manifests[existing].Version == manifest.Version)
            {
                problems.Add(new ManifestProblem(file, [$"duplicate engine id '{manifest.Id}'"]));
            }
            else if (IsNewer(manifest.Version, manifests[existing].Version))
            {
                manifests[existing] = manifest;
            }
        }

        foreach (var file in FindManifests(_bundledDir))
        {
            var result = ManifestLoader.LoadFile(file);
            if (result.Manifest is null)
            {
                problems.Add(new ManifestProblem(file, result.Errors));
            }
            else if (manifests.All(m => m.Id != result.Manifest.Id))
            {
                manifests.Add(result.Manifest with { EngineDir = Path.GetDirectoryName(Path.GetFullPath(file))!, Installed = false });
            }
        }

        foreach (var p in problems)
        {
            _logger.LogWarning("Invalid engine manifest {Path}: {Errors}", p.Path, string.Join("; ", p.Errors));
        }

        return new Scan(manifests, problems);
    }

    private sealed record Scan(IReadOnlyList<EngineManifest> Manifests, IReadOnlyList<ManifestProblem> Problems);
}
