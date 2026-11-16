using System.Collections.Concurrent;
using System.Diagnostics;
using System.Formats.Tar;
using System.IO.Compression;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Infrastructure.Engines;

/// <summary>Runs the external commands of an install (creating a virtual environment, pip); replaced in tests.</summary>
public interface IInstallCommandRunner
{
    /// <summary>Throws <see cref="InvalidOperationException"/> with the tail of the output when the command fails.</summary>
    Task RunAsync(string exe, IReadOnlyList<string> args, string workingDir, Action<string> onLine, CancellationToken ct);
}

public sealed class ProcessCommandRunner : IInstallCommandRunner
{
    public async Task RunAsync(string exe, IReadOnlyList<string> args, string workingDir, Action<string> onLine, CancellationToken ct)
    {
        var psi = new ProcessStartInfo(exe)
        {
            WorkingDirectory = workingDir,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            RedirectStandardInput = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.Environment["PIP_DISABLE_PIP_VERSION_CHECK"] = "1";
        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        var tail = new ConcurrentQueue<string>();
        void Line(string? line)
        {
            if (line is null)
            {
                return;
            }

            onLine(line);
            tail.Enqueue(line);
            while (tail.Count > 15 && tail.TryDequeue(out _))
            {
            }
        }

        using var process = new Process { StartInfo = psi, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, e) => Line(e.Data);
        process.ErrorDataReceived += (_, e) => Line(e.Data);
        try
        {
            process.Start();
        }
        catch (System.ComponentModel.Win32Exception e)
        {
            throw new InvalidOperationException($"cannot run '{exe}': {e.Message}");
        }

        process.StandardInput.Close();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        try
        {
            await process.WaitForExitAsync(ct);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            throw;
        }

        if (process.ExitCode != 0)
        {
            throw new InvalidOperationException($"'{exe} {string.Join(' ', args)}' exited with code {process.ExitCode}: {string.Join(" | ", tail)}");
        }
    }
}

/// <summary>
/// Installs an engine from a tarball: download (or a local file), SHA-256 check, extraction into
/// <c>EnginesDir/{id}/{version}</c>, a virtual environment for <c>python-venv</c> engines. The folder carries an
/// <c>.installing</c> marker until it is complete, so the catalog never sees a half-installed engine.
/// </summary>
public sealed partial class EngineInstaller(
    DirectoryEngineCatalog catalog,
    IServiceScopeFactory scopes,
    ITaskService tasks,
    IOptions<BrainOptions> options,
    IHttpClientFactory httpFactory,
    IInstallCommandRunner runner,
    TimeProvider time,
    ILogger<EngineInstaller> logger) : IEngineInstaller
{
    public const string HttpClientName = "engines";
    public const string InstallingMarker = ".installing";

    private const int BufferSize = 1 << 20;
    private static readonly TimeSpan ProgressInterval = TimeSpan.FromMilliseconds(300);

    // One install per engine at a time.
    private readonly ConcurrentDictionary<string, bool> _active = new();

    public async Task<Guid> StartAsync(string engineId, EngineInstallRequest request, Guid accountId, CancellationToken ct)
    {
        var manifest = catalog.Find(engineId) ?? throw new EngineInstallException(404, $"unknown engine '{engineId}'");
        var opts = options.Value;
        var target = Path.Combine(opts.EnginesDir!, manifest.Id, manifest.Version);
        if (Directory.Exists(target) && !File.Exists(Path.Combine(target, InstallingMarker)))
        {
            throw new EngineInstallException(409, $"engine '{engineId}' {manifest.Version} is already installed");
        }

        var source = request.Artifact ?? $"{opts.ReleaseUrl}/{manifest.Id}-{manifest.Version}-linux-x64.tar.gz";
        var isUrl = Uri.TryCreate(source, UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https";
        if (!isUrl && !(Path.IsPathRooted(source) && File.Exists(source)))
        {
            throw new EngineInstallException(422, $"artifact '{source}' is neither an http(s) URL nor an existing absolute file path");
        }

        if (request.Sha256 is { } sha && !Sha256Pattern().IsMatch(sha))
        {
            throw new EngineInstallException(422, "sha256 must be 64 hex characters");
        }

        if (request.Sha256 is null && !isUrl && !File.Exists(source + ".sha256"))
        {
            throw new EngineInstallException(422, $"give a sha256, or put '{source}.sha256' next to the artifact");
        }

        if (manifest.Runtime.Kind == RuntimeKind.PythonVenv
            && (!Directory.Exists(opts.SdkWheelDir) || !Directory.EnumerateFiles(opts.SdkWheelDir, "*.whl").Any()))
        {
            throw new EngineInstallException(422, $"the engine SDK wheel is missing from '{opts.SdkWheelDir}'");
        }

        if (!_active.TryAdd(engineId, true))
        {
            throw new EngineInstallException(409, $"engine '{engineId}' is already being installed");
        }

        try
        {
            var task = await tasks.CreateAsync(accountId, "core", "engine.install", TaskPriority.Batch, ct);
            tasks.Run(task.Id, async (progress, token) =>
            {
                try
                {
                    return await InstallAsync(manifest, source, isUrl, request.Sha256, accountId, progress, token);
                }
                finally
                {
                    _active.TryRemove(engineId, out _);
                }
            });
            return task.Id;
        }
        catch
        {
            _active.TryRemove(engineId, out _);
            throw;
        }
    }

    private async Task<string?> InstallAsync(EngineManifest manifest, string source, bool isUrl, string? sha256, Guid accountId, ITaskProgress progress, CancellationToken ct)
    {
        var opts = options.Value;
        var target = Path.Combine(opts.EnginesDir!, manifest.Id, manifest.Version);
        var tempDir = Path.Combine(opts.EnginesDir!, ".tmp");
        Directory.CreateDirectory(tempDir);
        var archive = source;
        var downloaded = false;
        try
        {
            if (isUrl)
            {
                archive = Path.Combine(tempDir, $"{manifest.Id}-{Guid.NewGuid():N}.tar.gz");
                downloaded = true;
                sha256 ??= await FetchChecksumAsync(source + ".sha256", ct);
                await DownloadAsync(source, archive, progress, ct);
            }
            else
            {
                sha256 ??= ParseChecksum(await File.ReadAllTextAsync(source + ".sha256", ct));
            }

            var size = new FileInfo(archive).Length;
            var hash = await HashAsync(archive, done => progress.ReportAsync(done, size, "verify"), ct);
            if (!hash.Equals(sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"sha256 mismatch for the artifact: expected {sha256}, got {hash}");
            }

            if (Directory.Exists(target))
            {
                Directory.Delete(target, recursive: true); // left by an install that did not finish
            }

            Directory.CreateDirectory(target);
            await File.WriteAllTextAsync(Path.Combine(target, InstallingMarker), "", ct);
            await progress.ReportAsync(0, 1, "extract");
            await using (var file = File.OpenRead(archive))
            await using (var gzip = new GZipStream(file, CompressionMode.Decompress))
            {
                await TarFile.ExtractToDirectoryAsync(gzip, target, overwriteFiles: true, ct);
            }

            CheckExtractedManifest(manifest, target);
            if (manifest.Runtime.Kind == RuntimeKind.PythonVenv)
            {
                await CreateVirtualEnvironmentAsync(target, progress, ct);
            }

            File.Delete(Path.Combine(target, InstallingMarker));
        }
        catch
        {
            DeleteQuietly(target);
            throw;
        }
        finally
        {
            if (downloaded)
            {
                DeleteFileQuietly(archive);
            }
        }

        catalog.Reload();
        await using (var scope = scopes.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            db.Audit(time, accountId, "engine.install", $"{manifest.Id} {manifest.Version}");
            await db.SaveChangesAsync(CancellationToken.None);
        }

        logger.LogInformation("engine {Engine} {Version} installed in {Path}", manifest.Id, manifest.Version, target);
        return JsonSerializer.Serialize(new { engine = manifest.Id, version = manifest.Version, path = target });
    }

    private static void CheckExtractedManifest(EngineManifest expected, string dir)
    {
        var file = Path.Combine(dir, "engine.yaml");
        if (!File.Exists(file))
        {
            throw new InvalidDataException("the artifact has no engine.yaml at its root");
        }

        var result = ManifestLoader.LoadFile(file);
        if (result.Manifest is null)
        {
            throw new InvalidDataException($"the artifact's engine.yaml is invalid: {string.Join("; ", result.Errors)}");
        }

        if (result.Manifest.Id != expected.Id || result.Manifest.Version != expected.Version)
        {
            throw new InvalidDataException(
                $"the artifact holds {result.Manifest.Id} {result.Manifest.Version}, expected {expected.Id} {expected.Version}");
        }
    }

    private async Task CreateVirtualEnvironmentAsync(string dir, ITaskProgress progress, CancellationToken ct)
    {
        var opts = options.Value;
        var venv = Path.Combine(dir, ".venv");
        var pip = Path.Combine(venv, "bin", "pip");
        void Log(string line) => logger.LogInformation("install: {Line}", line);

        await progress.ReportAsync(0, 1, "venv");
        await runner.RunAsync(opts.PythonExe, ["-m", "venv", venv], dir, Log, ct);
        await progress.ReportAsync(0, 1, "pip");
        if (File.Exists(Path.Combine(dir, "requirements.txt")))
        {
            await runner.RunAsync(pip, ["install", "--no-cache-dir", "-r", "requirements.txt"], dir, Log, ct);
        }

        var wheel = Directory.EnumerateFiles(opts.SdkWheelDir!, "*.whl").Order(StringComparer.Ordinal).Last();
        await runner.RunAsync(pip, ["install", "--no-cache-dir", wheel], dir, Log, ct);
    }

    private async Task<string> FetchChecksumAsync(string url, CancellationToken ct)
    {
        using var response = await httpFactory.CreateClient(HttpClientName).SendAsync(Request(url), ct);
        response.EnsureSuccessStatusCode();
        return ParseChecksum(await response.Content.ReadAsStringAsync(ct));
    }

    private static string ParseChecksum(string text)
    {
        var first = text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault() ?? "";
        return Sha256Pattern().IsMatch(first) ? first : throw new InvalidDataException("the .sha256 file does not start with a SHA-256");
    }

    private HttpRequestMessage Request(string url)
    {
        var request = new HttpRequestMessage(HttpMethod.Get, url);
        if (!string.IsNullOrEmpty(options.Value.ReleaseToken))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", options.Value.ReleaseToken);
        }

        return request;
    }

    private async Task DownloadAsync(string url, string path, ITaskProgress progress, CancellationToken ct)
    {
        using var response = await httpFactory.CreateClient(HttpClientName).SendAsync(Request(url), HttpCompletionOption.ResponseHeadersRead, ct);
        response.EnsureSuccessStatusCode();
        var total = response.Content.Headers.ContentLength ?? 0;
        await using var body = await response.Content.ReadAsStreamAsync(ct);
        await using var output = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, BufferSize, useAsync: true);
        var buffer = new byte[BufferSize];
        var clock = Stopwatch.StartNew();
        var last = TimeSpan.Zero;
        long done = 0;
        int read;
        while ((read = await body.ReadAsync(buffer, ct)) > 0)
        {
            await output.WriteAsync(buffer.AsMemory(0, read), ct);
            done += read;
            if (clock.Elapsed - last >= ProgressInterval)
            {
                last = clock.Elapsed;
                await progress.ReportAsync(done, total, "download");
            }
        }
    }

    private static async Task<string> HashAsync(string path, Func<long, Task> report, CancellationToken ct)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, useAsync: true);
        var buffer = new byte[BufferSize];
        var clock = Stopwatch.StartNew();
        var last = TimeSpan.Zero;
        long done = 0;
        int read;
        while ((read = await input.ReadAsync(buffer, ct)) > 0)
        {
            sha.AppendData(buffer, 0, read);
            done += read;
            if (clock.Elapsed - last >= ProgressInterval)
            {
                last = clock.Elapsed;
                await report(done);
            }
        }

        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }

    private static void DeleteQuietly(string dir)
    {
        try
        {
            Directory.Delete(dir, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // best effort: the marker keeps the leftovers out of the catalog
        }
    }

    private static void DeleteFileQuietly(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
            // temp file, removed with the next clean-up of the engines folder
        }
    }

    [GeneratedRegex("^[0-9a-fA-F]{64}$")]
    private static partial Regex Sha256Pattern();
}
