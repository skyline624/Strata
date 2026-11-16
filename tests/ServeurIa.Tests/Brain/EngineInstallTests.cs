using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Tests.Brain;

public sealed class EngineInstallTests : IDisposable
{
    private const string Version = "0.0.1";
    private readonly string _work = Directory.CreateTempSubdirectory("sia-artifact-").FullName;

    public void Dispose() => Directory.Delete(_work, recursive: true);

    private static string Manifest(string id = "test-engine", string version = Version, string kind = "dotnet") => $$"""
        id: {{id}}
        module: llm
        version: {{version}}
        runtime:
          kind: {{kind}}
          command: ["dotnet", "{engineDir}/engine.dll"]
        requirements:
          gpus: { min: 0, max: 1 }
          startupTimeoutSeconds: 5
        """;

    /// <summary>Writes a tar.gz of <paramref name="entries"/> and returns its path and SHA-256.</summary>
    private (string Path, string Sha256) Artifact(IReadOnlyDictionary<string, string> entries, string name = "engine.tar.gz")
    {
        var path = Path.Combine(_work, name);
        using (var file = File.Create(path))
        using (var gzip = new GZipStream(file, CompressionLevel.Fastest))
        using (var writer = new TarWriter(gzip))
        {
            foreach (var (entry, content) in entries)
            {
                writer.WriteEntry(new UstarTarEntry(TarEntryType.RegularFile, entry) { DataStream = new MemoryStream(Encoding.UTF8.GetBytes(content)) });
            }
        }

        return (path, Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path))));
    }

    private (string Path, string Sha256) GoodArtifact(string manifest) =>
        Artifact(new Dictionary<string, string> { ["engine.yaml"] = manifest, ["engine.dll"] = "binary", ["lib/native.so"] = "elf" });

    private static async Task<JsonElement> StartInstallAsync(HttpClient admin, object? body, HttpStatusCode expected = HttpStatusCode.Accepted)
    {
        var response = await admin.PostAsJsonAsync("/api/engines/test-engine/install", body ?? new { });
        Assert.Equal(expected, response.StatusCode);
        return await BrainFactory.Json(response);
    }

    private static async Task<JsonElement> WaitForTaskAsync(HttpClient client, JsonElement started, string expectedState)
    {
        var id = started.GetProperty("taskId").GetGuid();
        JsonElement last = default;
        await BrainFactory.WaitUntil(async () =>
        {
            last = await client.GetFromJsonAsync<JsonElement>($"/api/tasks/{id}");
            return last.GetProperty("state").GetString() is "Succeeded" or "Failed" or "Cancelled";
        });
        Assert.Equal(expectedState, last.GetProperty("state").GetString());
        return last;
    }

    private static async Task<bool> InstalledAsync(HttpClient admin) =>
        (await admin.GetFromJsonAsync<JsonElement>("/api/engines")).EnumerateArray().Single(e => e.GetProperty("id").GetString() == "test-engine").GetProperty("installed").GetBoolean();

    [Fact]
    public async Task ALocalArtifactIsVerifiedExtractedAndTheEngineBecomesInstalled()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var artifact = GoodArtifact(Manifest());
        Assert.False(await InstalledAsync(admin));

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        var task = await WaitForTaskAsync(admin, started, "Succeeded");

        var dir = Path.Combine(factory.EnginesDir, "test-engine", Version);
        Assert.Equal("binary", await File.ReadAllTextAsync(Path.Combine(dir, "engine.dll")));
        Assert.True(File.Exists(Path.Combine(dir, "lib", "native.so")));
        Assert.False(File.Exists(Path.Combine(dir, EngineInstaller.InstallingMarker)));
        Assert.Contains(dir.Replace("\\", "\\\\", StringComparison.Ordinal), task.GetProperty("resultJson").GetString());
        Assert.True(await InstalledAsync(admin));

        var again = await admin.PostAsJsonAsync("/api/engines/test-engine/install", new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        Assert.Equal(HttpStatusCode.Conflict, again.StatusCode);
    }

    [Fact]
    public async Task TheChecksumCanSitNextToTheArtifact()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var artifact = GoodArtifact(Manifest());

        await StartInstallAsync(admin, new { artifact = artifact.Path }, HttpStatusCode.UnprocessableEntity);
        await File.WriteAllTextAsync(artifact.Path + ".sha256", $"{artifact.Sha256}  engine.tar.gz\n");
        var started = await StartInstallAsync(admin, new { artifact = artifact.Path });

        await WaitForTaskAsync(admin, started, "Succeeded");
        Assert.True(await InstalledAsync(admin));
    }

    [Fact]
    public async Task AWrongChecksumFailsTheTaskAndLeavesNothingInstalled()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var artifact = GoodArtifact(Manifest());

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = new string('a', 64) });
        var task = await WaitForTaskAsync(admin, started, "Failed");

        Assert.Contains("sha256 mismatch", task.GetProperty("error").GetString());
        Assert.False(Directory.Exists(Path.Combine(factory.EnginesDir, "test-engine", Version)));
        Assert.False(await InstalledAsync(admin));
    }

    [Fact]
    public async Task AnArtifactThatEscapesItsFolderIsRefused()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var artifact = Artifact(new Dictionary<string, string> { ["engine.yaml"] = Manifest(), ["../../evil.txt"] = "x" });

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        await WaitForTaskAsync(admin, started, "Failed");

        Assert.False(File.Exists(Path.Combine(factory.EnginesDir, "evil.txt")));
        Assert.False(File.Exists(Path.Combine(factory.Dir, "evil.txt")));
        Assert.False(Directory.Exists(Path.Combine(factory.EnginesDir, "test-engine", Version)));
    }

    [Fact]
    public async Task AnArtifactOfAnotherEngineOrVersionIsRefused()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var artifact = GoodArtifact(Manifest(version: "9.9.9"));

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        var task = await WaitForTaskAsync(admin, started, "Failed");

        Assert.Contains("expected test-engine 0.0.1", task.GetProperty("error").GetString());
        Assert.False(await InstalledAsync(admin));
    }

    [Fact]
    public async Task AReleaseUrlIsDownloadedWithItsChecksumFile()
    {
        var artifact = GoodArtifact(Manifest());
        var bytes = await File.ReadAllBytesAsync(artifact.Path);
        var requests = new List<string>();
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        await using var server = builder.Build();
        server.MapGet("/{**path}", (HttpContext ctx) =>
        {
            requests.Add(ctx.Request.Path.Value!);
            return ctx.Request.Path.Value!.EndsWith(".sha256", StringComparison.Ordinal)
                ? Results.Text($"{artifact.Sha256}  test-engine-{Version}-linux-x64.tar.gz\n")
                : Results.File(bytes, "application/gzip");
        });
        await server.StartAsync();
        using var factory = new BrainFactory(
            bundledManifest: Manifest(),
            settings: new Dictionary<string, string?> { ["ReleaseUrl"] = server.Urls.First() + "/releases/download/v1" });
        using var admin = await factory.AdminAsync();

        var started = await StartInstallAsync(admin, null);
        await WaitForTaskAsync(admin, started, "Succeeded");

        Assert.Equal([$"/releases/download/v1/test-engine-{Version}-linux-x64.tar.gz.sha256", $"/releases/download/v1/test-engine-{Version}-linux-x64.tar.gz"], requests);
        Assert.True(await InstalledAsync(admin));
        Assert.Empty(Directory.EnumerateFiles(Path.Combine(factory.EnginesDir, ".tmp")));
    }

    [Fact]
    public async Task APythonEngineGetsAVirtualEnvironmentWithItsRequirementsAndTheSdk()
    {
        var runner = new RecordingRunner();
        var wheels = Directory.CreateDirectory(Path.Combine(_work, "sdk")).FullName;
        await File.WriteAllTextAsync(Path.Combine(wheels, "serveur_ia_engine-0.1.0-py3-none-any.whl"), "wheel");
        var manifest = Manifest(kind: "python-venv");
        using var factory = new BrainFactory(
            bundledManifest: manifest,
            configure: services => services.AddSingleton<IInstallCommandRunner>(runner),
            settings: new Dictionary<string, string?> { ["SdkWheelDir"] = wheels });
        using var admin = await factory.AdminAsync();
        var artifact = Artifact(new Dictionary<string, string> { ["engine.yaml"] = manifest, ["requirements.txt"] = "numpy==1\n" });

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        await WaitForTaskAsync(admin, started, "Succeeded");

        var dir = Path.Combine(factory.EnginesDir, "test-engine", Version);
        var venv = Path.Combine(dir, ".venv");
        Assert.Equal(
            [
                $"python3.12 -m venv {venv} @ {dir}",
                $"{Path.Combine(venv, "bin", "pip")} install --no-cache-dir -r requirements.txt @ {dir}",
                $"{Path.Combine(venv, "bin", "pip")} install --no-cache-dir {Path.Combine(wheels, "serveur_ia_engine-0.1.0-py3-none-any.whl")} @ {dir}",
            ],
            runner.Calls);
    }

    [Fact]
    public async Task AFailingPipLeavesNoHalfInstalledEngine()
    {
        var wheels = Directory.CreateDirectory(Path.Combine(_work, "sdk")).FullName;
        await File.WriteAllTextAsync(Path.Combine(wheels, "sdk-0.1.0-py3-none-any.whl"), "wheel");
        var manifest = Manifest(kind: "python-venv");
        using var factory = new BrainFactory(
            bundledManifest: manifest,
            configure: services => services.AddSingleton<IInstallCommandRunner>(new RecordingRunner { FailOn = "-r" }),
            settings: new Dictionary<string, string?> { ["SdkWheelDir"] = wheels });
        using var admin = await factory.AdminAsync();
        var artifact = Artifact(new Dictionary<string, string> { ["engine.yaml"] = manifest, ["requirements.txt"] = "nope\n" });

        var started = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 });
        var task = await WaitForTaskAsync(admin, started, "Failed");

        Assert.Contains("no matching distribution", task.GetProperty("error").GetString());
        Assert.False(Directory.Exists(Path.Combine(factory.EnginesDir, "test-engine", Version)));
        Assert.False(await InstalledAsync(admin));
    }

    [Fact]
    public async Task APythonEngineNeedsTheSdkWheelInTheImage()
    {
        var manifest = Manifest(kind: "python-venv");
        using var factory = new BrainFactory(bundledManifest: manifest, settings: new Dictionary<string, string?> { ["SdkWheelDir"] = Path.Combine(_work, "none") });
        using var admin = await factory.AdminAsync();
        var artifact = Artifact(new Dictionary<string, string> { ["engine.yaml"] = manifest });

        var problem = await StartInstallAsync(admin, new { artifact = artifact.Path, sha256 = artifact.Sha256 }, HttpStatusCode.UnprocessableEntity);

        Assert.Contains("SDK wheel", problem.GetProperty("detail").GetString());
    }

    [Fact]
    public async Task OnlyAnAdminInstallsAndUnknownEnginesAreNotFound()
    {
        using var factory = new BrainFactory(bundledManifest: Manifest());
        using var admin = await factory.AdminAsync();
        var key = await factory.CreateKeyAsync(admin, "llm");

        var unauthenticated = await factory.NewClient().PostAsJsonAsync("/api/engines/test-engine/install", new { });
        var forbidden = await factory.KeyClient(key).PostAsJsonAsync("/api/engines/test-engine/install", new { });
        var unknown = await admin.PostAsJsonAsync("/api/engines/nope/install", new { });
        var nothing = await admin.PostAsJsonAsync("/api/engines/test-engine/install", new { artifact = Path.Combine(_work, "missing.tar.gz"), sha256 = new string('a', 64) });

        Assert.Equal(HttpStatusCode.Unauthorized, unauthenticated.StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, forbidden.StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, unknown.StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, nothing.StatusCode);
    }

    private sealed class RecordingRunner : IInstallCommandRunner
    {
        public List<string> Calls { get; } = [];

        public string? FailOn { get; init; }

        public Task RunAsync(string exe, IReadOnlyList<string> args, string workingDir, Action<string> onLine, CancellationToken ct)
        {
            Calls.Add($"{exe} {string.Join(' ', args)} @ {workingDir}");
            return FailOn is not null && args.Contains(FailOn)
                ? throw new InvalidOperationException("ERROR: no matching distribution found")
                : Task.CompletedTask;
        }
    }
}
