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

    private static string WithVersion(string id, string version) =>
        Valid.Replace("{0}", id, StringComparison.Ordinal).Replace("1.0.0", version, StringComparison.Ordinal);

    [Fact]
    public void BundledManifestsOnlyFillTheEnginesThatAreNotInstalled()
    {
        Write("installed/voice/1.0.0/engine.yaml", WithVersion("voice", "1.0.0"));
        Write("bundled/voice/engine.yaml", WithVersion("voice", "2.0.0"));
        Write("bundled/strata/engine.yaml", WithVersion("strata", "3.0.0"));

        var catalog = new DirectoryEngineCatalog(Path.Combine(_dir, "installed"), NullLogger.Instance, Path.Combine(_dir, "bundled"));

        var voice = catalog.Find("voice")!;
        Assert.True(voice.Installed);
        Assert.Equal("1.0.0", voice.Version);
        var strata = catalog.Find("strata")!;
        Assert.False(strata.Installed);
        Assert.Equal(Path.Combine(_dir, "bundled", "strata"), strata.EngineDir);
        Assert.Empty(catalog.Problems);
    }

    [Fact]
    public void TheHighestInstalledVersionWinsAndTheSameVersionTwiceIsAProblem()
    {
        Write("e/voice/0.9.0/engine.yaml", WithVersion("voice", "0.9.0"));
        Write("e/voice/0.10.0/engine.yaml", WithVersion("voice", "0.10.0"));
        Write("e/other/1/engine.yaml", WithVersion("other", "1.0.0"));
        Write("e/other/copy/engine.yaml", WithVersion("other", "1.0.0"));

        var catalog = new DirectoryEngineCatalog(Path.Combine(_dir, "e"), NullLogger.Instance);

        Assert.Equal("0.10.0", catalog.Find("voice")!.Version);
        Assert.Single(catalog.Problems);
    }

    [Fact]
    public void AnInstallInProgressIsInvisibleAndReloadSeesNewEngines()
    {
        Write("e/voice/1.0.0/engine.yaml", WithVersion("voice", "1.0.0"));
        Write("e/voice/1.0.0/.installing", "");
        var catalog = new DirectoryEngineCatalog(Path.Combine(_dir, "e"), NullLogger.Instance);
        Assert.Empty(catalog.All);

        File.Delete(Path.Combine(_dir, "e", "voice", "1.0.0", ".installing"));
        Assert.Empty(catalog.All);
        catalog.Reload();

        Assert.Equal("voice", Assert.Single(catalog.All).Id);
    }
}
