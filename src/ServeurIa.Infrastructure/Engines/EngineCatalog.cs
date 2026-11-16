using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;

namespace ServeurIa.Infrastructure.Engines;

public sealed record ManifestProblem(string Path, IReadOnlyList<string> Errors);

/// <summary>Finds every <c>engine.yaml</c> under <see cref="BrainOptions.EnginesDir"/>. A bad manifest is reported, never fatal.</summary>
public sealed class EngineCatalog : IEngineCatalog
{
    private static readonly HashSet<string> SkippedDirs = new(StringComparer.OrdinalIgnoreCase) { "bin", "obj", "node_modules", ".git", ".venv" };
    private readonly string _enginesDir;
    private readonly ILogger _logger;
    private (IReadOnlyList<EngineManifest> Engines, IReadOnlyList<ManifestProblem> Problems) _loaded;

    public EngineCatalog(IOptions<BrainOptions> options, ILogger<EngineCatalog> logger)
        : this(options.Value.EnginesDir, logger)
    {
    }

    public EngineCatalog(string enginesDir, ILogger logger)
    {
        _enginesDir = enginesDir;
        _logger = logger;
        Reload();
    }

    public IReadOnlyList<EngineManifest> All => _loaded.Engines;

    public IReadOnlyList<ManifestProblem> Problems => _loaded.Problems;

    public EngineManifest? Find(string id) => All.FirstOrDefault(e => e.Id == id);

    public void Reload()
    {
        var engines = new List<EngineManifest>();
        var problems = new List<ManifestProblem>();
        if (Directory.Exists(_enginesDir))
        {
            foreach (var file in Discover(_enginesDir))
            {
                var result = ManifestLoader.LoadFile(file);
                if (result.Manifest is not { } manifest)
                {
                    problems.Add(new ManifestProblem(file, result.Errors));
                }
                else if (engines.Any(e => e.Id == manifest.Id))
                {
                    problems.Add(new ManifestProblem(file, [$"duplicate engine id '{manifest.Id}'"]));
                }
                else
                {
                    engines.Add(manifest with { EngineDir = Path.GetDirectoryName(Path.GetFullPath(file))! });
                }
            }
        }

        foreach (var p in problems)
        {
            _logger.LogWarning("invalid engine manifest {Path}: {Errors}", p.Path, string.Join("; ", p.Errors));
        }

        _loaded = (engines, problems);
    }

    private static IEnumerable<string> Discover(string dir)
    {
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

            foreach (var found in Discover(sub))
            {
                yield return found;
            }
        }
    }
}
