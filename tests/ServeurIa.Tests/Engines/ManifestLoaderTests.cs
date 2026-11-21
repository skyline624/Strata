using ServeurIa.Core.Engines;
using ServeurIa.Engine.Sdk;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Tests.Engines;

public class ManifestLoaderTests
{
    private const string Valid = """
        id: strata
        module: llm
        version: 0.1.58
        runtime:
          kind: native
          command: ["{engineDir}/bin/strata-grpc", "--socket", "{socket}"]
          workingDir: "{engineDir}"
          env: { KEY: value }
        requirements:
          gpus: { min: 1, max: 2 }
          vramMibPerGpu: 22000
          hostRamMib: 65000
          minComputeCapability: "8.6"
          startupTimeoutSeconds: 600
        profiles:
          normal: { args: ["--max-context", "262144"] }
          game: { args: ["--max-context", "65536"] }
        models:
          - id: qwen3.8-flash-next-iq3s
            repo: ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
            revision: ed59f92
            license: { id: qwen-community-1.0, url: "https://example.com/license" }
            files:
              - { path: IQ3_S/model-00001-of-00002.gguf, bytes: 54817524224, sha256: 4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e }
        """;

    [Fact]
    public void ParsesAFullManifest()
    {
        var result = ManifestLoader.Parse(Valid);

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        var m = result.Manifest!;
        Assert.Equal("strata", m.Id);
        Assert.Equal("llm", m.Module);
        Assert.Equal("0.1.58", m.Version);
        Assert.Equal(RuntimeKind.Native, m.Runtime.Kind);
        Assert.Equal(["{engineDir}/bin/strata-grpc", "--socket", "{socket}"], m.Runtime.Command);
        Assert.Equal("{engineDir}", m.Runtime.WorkingDir);
        Assert.Equal("value", m.Runtime.Env["KEY"]);
        Assert.Equal(new GpuRange(1, 2), m.Requirements.Gpus);
        Assert.Equal(22000, m.Requirements.VramMibPerGpu);
        Assert.Equal(65000, m.Requirements.HostRamMib);
        Assert.Equal("8.6", m.Requirements.MinComputeCapability);
        Assert.Equal(600, m.Requirements.StartupTimeoutSeconds);
        Assert.Equal(["--max-context", "65536"], m.Profiles["game"].Args);
        var model = Assert.Single(m.Models);
        Assert.Equal("qwen-community-1.0", model.License.Id);
        Assert.Equal(54817524224L, Assert.Single(model.Files).Bytes);
    }

    [Fact]
    public void ParsesTheFakeEngineManifestFile()
    {
        var result = ManifestLoader.LoadFile(Path.Combine(FakeEngineProcess.SourceDir, "engine.yaml"));

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        Assert.Equal(RuntimeKind.Dotnet, result.Manifest!.Runtime.Kind);
    }

    [Theory]
    [InlineData("strata")]
    [InlineData("maya")]
    public void ParsesTheShippedLlmEngineManifests(string engine)
    {
        var dir = Path.Combine(Directory.GetParent(FakeEngineProcess.SourceDir)!.Parent!.FullName, "modules", "llm", "engines", engine);
        var result = ManifestLoader.LoadFile(Path.Combine(dir, "engine.yaml"));

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        var m = result.Manifest!;
        Assert.Equal(engine, m.Id);
        Assert.Equal("llm", m.Module);
        Assert.Equal(RuntimeKind.PythonVenv, m.Runtime.Kind);
        Assert.Equal(["game", "normal"], m.Profiles.Keys.Order());
        // Strata: 2 GGUF shards + mmproj; Maya: 3 GGUF + the vision mmproj and vocab.
        Assert.Equal(engine == "maya" ? 5 : 3, Assert.Single(m.Models).Files.Count);

        // Every config template the command or a profile points at is in the tree.
        var templates = m.Runtime.Command.Concat(m.Profiles.Values.SelectMany(p => p.Args)).Where(a => a.StartsWith("{engineDir}/config/", StringComparison.Ordinal));
        foreach (var template in templates)
        {
            Assert.True(File.Exists(template.Replace("{engineDir}", dir, StringComparison.Ordinal)), template);
        }
    }

    [Fact]
    public void EveryEngineManifestUnderModulesLoads()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "ServeurIa.slnx")))
        {
            root = root.Parent;
        }

        var sep = Path.DirectorySeparatorChar;
        var files = Directory.EnumerateFiles(Path.Combine(root!.FullName, "modules"), "engine.yaml", SearchOption.AllDirectories)
            .Where(f => !f.Contains($"{sep}bin{sep}", StringComparison.Ordinal) && !f.Contains($"{sep}obj{sep}", StringComparison.Ordinal))
            .ToList();

        Assert.NotEmpty(files);
        foreach (var file in files)
        {
            var result = ManifestLoader.LoadFile(file);
            Assert.True(result.IsValid, $"{file}: {string.Join("; ", result.Errors)}");
        }
    }

    [Fact]
    public void AnAudioEngineThatNeedsTwoCardsLoads()
    {
        // The shape of a second audio engine (Drama 3): module audio, both cards, its model under the one id callers name.
        var result = ManifestLoader.Parse("""
            id: drama
            module: audio
            version: 0.1.0
            runtime:
              kind: native
              command: ["/opt/venv-drama/bin/python", "{engineDir}/serve.py", "--socket", "{socket}"]
              workingDir: "{engineDir}"
            requirements:
              gpus: { min: 2, max: 2 }
              minComputeCapability: "8.0"
              vramMibPerGpu: 20000
              hostRamMib: 32768
              startupTimeoutSeconds: 300
              idleTimeoutSeconds: 300
            profiles:
              normal: { args: [] }
            models:
              - id: drama-3
                repo: fishaudio/drama-3
                revision: main
                license: { id: mit }
                files:
                  - { path: model.safetensors, bytes: 1024, sha256: 4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e }
            """);

        Assert.True(result.IsValid, string.Join("; ", result.Errors));
        var m = result.Manifest!;
        Assert.Equal("audio", m.Module);
        Assert.Equal(new GpuRange(2, 2), m.Requirements.Gpus);
        Assert.Equal("drama-3", Assert.Single(m.Models).Id);
    }

    [Theory]
    [InlineData("id: strata", "id: Bad_Id", "id 'Bad_Id' must match")]
    [InlineData("id: strata\n", "", "id is required")]
    [InlineData("module: llm", "module: ''", "module is required")]
    [InlineData("kind: native", "kind: docker", "runtime.kind 'docker' is unknown")]
    [InlineData("kind: native", "kind: ''", "runtime.kind '' is unknown")]
    [InlineData("""command: ["{engineDir}/bin/strata-grpc", "--socket", "{socket}"]""", "command: []", "runtime.command must be")]
    [InlineData("gpus: { min: 1, max: 2 }", "gpus: { min: 3, max: 2 }", "min (3) must be <= max (2)")]
    [InlineData("minComputeCapability: \"8.6\"", "minComputeCapability: abc", "minComputeCapability 'abc'")]
    [InlineData("startupTimeoutSeconds: 600", "startupTimeoutSeconds: 0", "startupTimeoutSeconds must be > 0")]
    [InlineData("startupTimeoutSeconds: 600", "startupTimeoutSeconds: 600\n  idleTimeoutSeconds: -5", "idleTimeoutSeconds must be >= 0")]
    [InlineData("vramMibPerGpu: 22000", "vramMibPerGpu: -1", "vramMibPerGpu must be >= 0")]
    [InlineData("bytes: 54817524224", "bytes: 0", "models[0].files[0].bytes must be > 0")]
    [InlineData("sha256: 4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e4c1e", "sha256: 4c1e", "files[0].sha256 must be 64 hex")]
    [InlineData("revision: ed59f92", "revision: ''", "models[0].revision is required")]
    [InlineData("license: { id: qwen-community-1.0, url: \"https://example.com/license\" }", "license: {}", "models[0].license.id is required")]
    [InlineData("module: llm", "unknownKey: 1\nmodule: llm", "invalid YAML")]
    public void RejectsEachKindOfInvalidManifest(string from, string to, string expectedError)
    {
        var result = ManifestLoader.Parse(Valid.Replace(from, to, StringComparison.Ordinal));

        Assert.False(result.IsValid);
        Assert.Contains(result.Errors, e => e.Contains(expectedError, StringComparison.Ordinal));
    }

    [Fact]
    public void TheIdleTimeoutOfAnEngineIsOptional()
    {
        Assert.Null(ManifestLoader.Parse(Valid).Manifest!.Requirements.IdleTimeoutSeconds);
        Assert.Equal(0, ManifestLoader.Parse(Valid.Replace("startupTimeoutSeconds: 600", "startupTimeoutSeconds: 600\n  idleTimeoutSeconds: 0", StringComparison.Ordinal)).Manifest!.Requirements.IdleTimeoutSeconds);
    }

    [Fact]
    public void RejectsAModelWithoutFiles()
    {
        var yaml = Valid[..Valid.IndexOf("    files:", StringComparison.Ordinal)] + "    files: []";

        Assert.Contains(ManifestLoader.Parse(yaml).Errors, e => e.Contains("models[0].files must not be empty", StringComparison.Ordinal));
    }

    [Fact]
    public void ReportsEveryProblemAtOnce()
    {
        var result = ManifestLoader.Parse("""
            id: BAD
            module: ""
            runtime: { kind: nope, command: [] }
            requirements: { gpus: { min: 2, max: 1 } }
            """);

        Assert.False(result.IsValid);
        Assert.True(result.Errors.Count >= 5, string.Join("; ", result.Errors));
    }

    [Fact]
    public void RejectsEmptyAndMalformedDocuments()
    {
        Assert.Equal(["manifest is empty"], ManifestLoader.Parse("").Errors);
        Assert.StartsWith("invalid YAML", Assert.Single(ManifestLoader.Parse("id: [unclosed").Errors), StringComparison.Ordinal);
    }

    [Fact]
    public void SubstitutesPlaceholders()
    {
        var value = ManifestPlaceholders.Substitute("{engineDir}/bin --m {modelsDir} --d {dataDir} --s {socket}", "/e", "/m", "/d", "/s.sock");

        Assert.Equal("/e/bin --m /m --d /d --s /s.sock", value);
    }

    [Theory]
    [InlineData(new[] { "--socket", "/a.sock" }, "/a.sock", "dflt", null)]
    [InlineData(new[] { "--socket=/a.sock", "--engine-id=x", "--profile", "game", "--max-context", "5" }, "/a.sock", "x", "game")]
    public void ParsesLaunchArguments(string[] args, string socket, string engineId, string? profile)
    {
        var launch = EngineLaunch.Parse(args, "dflt");

        Assert.Equal(new EngineLaunch(socket, engineId, profile), launch);
    }

    [Fact]
    public void LaunchWithoutSocketIsRejected() =>
        Assert.Throws<ArgumentException>(() => EngineLaunch.Parse(["--engine-id", "x"], "dflt"));
}
