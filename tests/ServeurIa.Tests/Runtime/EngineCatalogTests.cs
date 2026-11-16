using Microsoft.Extensions.Logging.Abstractions;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Tests.Runtime;

public sealed class EngineCatalogTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "sia-cat" + Guid.NewGuid().ToString("N")[..6]);

    public EngineCatalogTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private const string Valid = """
        id: {0}
        module: llm
        version: 1.0.0
        runtime: { kind: native, command: ["engine"] }
        requirements:
          gpus: { min: 1, max: 2 }
          vramMibPerGpu: 8000
          hostRamMib: 1000
        """;

    private void Write(string relative, string content)
    {
        var path = Path.Combine(_dir, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, content);
    }

    [Fact]
    public void FindsManifestsRecursivelyAndRemembersTheirDirectory()
    {
        Write("llm/qwen/engine.yaml", Valid.Replace("{0}", "qwen", StringComparison.Ordinal));
        Write("audio/voice/engine.yaml", Valid.Replace("{0}", "voice", StringComparison.Ordinal));

        var catalog = new DirectoryEngineCatalog(_dir, NullLogger.Instance);

        Assert.Equal(["voice", "qwen"], catalog.All.Select(e => e.Id));
        Assert.Equal(Path.Combine(_dir, "llm", "qwen"), catalog.Find("qwen")!.EngineDir);
        Assert.Null(catalog.Find("nope"));
        Assert.Empty(catalog.Problems);
        Assert.Equal(1, catalog.Find("qwen")!.Requirements.MaxConcurrency);
    }

    [Fact]
    public void ABadManifestIsReportedAndTheOthersStillLoad()
    {
        Write("good/engine.yaml", Valid.Replace("{0}", "good", StringComparison.Ordinal));
        Write("bad/engine.yaml", "id: BAD ID\nmodule: llm\n");
        Write("broken/engine.yaml", "not: [yaml");
        Write("dup/engine.yaml", Valid.Replace("{0}", "good", StringComparison.Ordinal));

        var catalog = new DirectoryEngineCatalog(_dir, NullLogger.Instance);

        Assert.Equal(["good"], catalog.All.Select(e => e.Id));
        Assert.Equal(3, catalog.Problems.Count);
        Assert.Contains(catalog.Problems, p => p.Path.Contains("bad", StringComparison.Ordinal) && p.Errors.Any(e => e.Contains("id", StringComparison.Ordinal)));
        Assert.Contains(catalog.Problems, p => p.Errors.Any(e => e.Contains("duplicate", StringComparison.Ordinal)));
    }

    [Fact]
    public void BuildOutputDirectoriesAreSkipped()
    {
        Write("llm/qwen/engine.yaml", Valid.Replace("{0}", "qwen", StringComparison.Ordinal));
        Write("llm/qwen/bin/Debug/engine.yaml", Valid.Replace("{0}", "qwen", StringComparison.Ordinal));
        Write("llm/qwen/obj/engine.yaml", Valid.Replace("{0}", "qwen", StringComparison.Ordinal));

        var catalog = new DirectoryEngineCatalog(_dir, NullLogger.Instance);

        Assert.Single(catalog.All);
        Assert.Empty(catalog.Problems);
    }

    [Fact]
    public void AMissingOrEmptyDirectoryGivesAnEmptyCatalog()
    {
        Assert.Empty(new DirectoryEngineCatalog(Path.Combine(_dir, "nope"), NullLogger.Instance).All);
        Assert.Empty(new DirectoryEngineCatalog("", NullLogger.Instance).All);
    }

    [Fact]
    public void MaxConcurrencyIsReadFromTheManifestAndValidated()
    {
        var ok = ManifestLoader.Parse(Valid.Replace("{0}", "x", StringComparison.Ordinal) + "\n  maxConcurrency: 4\n");
        var bad = ManifestLoader.Parse(Valid.Replace("{0}", "x", StringComparison.Ordinal) + "\n  maxConcurrency: 0\n");

        Assert.Equal(4, ok.Manifest!.Requirements.MaxConcurrency);
        Assert.Contains("requirements.maxConcurrency must be >= 1", bad.Errors);
    }
}
