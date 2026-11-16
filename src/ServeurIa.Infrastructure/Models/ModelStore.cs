using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Infrastructure.Tasks;

namespace ServeurIa.Infrastructure.Models;

public static class ModelStoreExtensions
{
    public const string HttpClientName = "models";

    public static IServiceCollection AddModelStore(this IServiceCollection services)
    {
        services.AddTasks();
        services.AddEngineCatalog();
        services.AddHttpClient(HttpClientName, c => c.Timeout = Timeout.InfiniteTimeSpan);
        services.TryAddSingleton<IModelStore, ModelStore>();
        return services;
    }
}

/// <summary>
/// Files of the models declared in manifests. A download writes <c>file.part</c>, resumes it with a Range
/// request, checks the SHA-256, then moves it into place. An import records existing files without copying them.
/// </summary>
public sealed class ModelStore(
    IEngineCatalog catalog,
    IServiceScopeFactory scopes,
    ITaskService tasks,
    IOptions<BrainOptions> options,
    IHttpClientFactory httpFactory,
    TimeProvider time,
    ILogger<ModelStore> logger) : IModelStore
{
    private const int BufferSize = 1 << 20;
    private static readonly TimeSpan ProgressInterval = TimeSpan.FromMilliseconds(300);

    // One transfer per model at a time.
    private readonly ConcurrentDictionary<string, bool> _active = new();

    public async Task<IReadOnlyList<ModelStatus>> ListAsync(CancellationToken ct)
    {
        var (records, accepted) = await LoadAsync(ct);
        return catalog.All
            .SelectMany(m => m.Models.Select(spec => ToStatus(m.Id, spec, records, accepted)))
            .ToList();
    }

    public async Task<ModelStatus> AcceptLicenseAsync(string engineId, string modelId, Guid accountId, CancellationToken ct)
    {
        var spec = Find(engineId, modelId);
        await using (var scope = scopes.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var already = await db.LicenseAcceptances.AnyAsync(
                l => l.AccountId == accountId && l.EngineId == engineId && l.ModelId == modelId && l.LicenseId == spec.License.Id, ct);
            if (!already)
            {
                db.LicenseAcceptances.Add(new LicenseAcceptance
                {
                    AccountId = accountId,
                    EngineId = engineId,
                    ModelId = modelId,
                    LicenseId = spec.License.Id,
                    AcceptedAt = time.GetUtcNow(),
                });
                db.Audit(time, accountId, "license.accept", $"{engineId}/{modelId} {spec.License.Id}");
                await db.SaveChangesAsync(ct);
            }
        }

        var (records, accepted) = await LoadAsync(ct);
        return ToStatus(engineId, spec, records, accepted);
    }

    public async Task<Guid> StartDownloadAsync(string engineId, string modelId, Guid accountId, CancellationToken ct)
    {
        var spec = Find(engineId, modelId);
        var (_, accepted) = await LoadAsync(ct);
        if (!accepted.Contains((engineId, modelId, spec.License.Id)))
        {
            throw new ModelException(409, $"licence '{spec.License.Id}' must be accepted before downloading {engineId}/{modelId}");
        }

        return await StartTransferAsync(
            engineId, modelId, accountId, "model.download",
            async () => await PrepareRecordsAsync(engineId, spec, ModelSource.Downloaded, null, ModelState.Pending, ct),
            (records, progress, token) => DownloadAsync(spec, records, progress, token),
            ct);
    }

    public async Task<Guid> ImportAsync(string engineId, string modelId, IReadOnlyDictionary<string, string> fileMap, IReadOnlyCollection<string>? alternatives, Guid accountId, CancellationToken ct)
    {
        var spec = Find(engineId, modelId);
        var alternative = (alternatives ?? []).ToHashSet();
        if (alternative.Any(a => !fileMap.ContainsKey(a)))
        {
            throw new ModelException(422, $"alternatives must be files of the fileMap: {string.Join(", ", alternative.Where(a => !fileMap.ContainsKey(a)))}");
        }

        var paths = new Dictionary<string, string>();
        var wanted = spec.Files.Select(f => f.Path).ToHashSet();
        if (fileMap.Keys.Any(k => !wanted.Contains(k)))
        {
            throw new ModelException(422, $"fileMap contains files not in the manifest: {string.Join(", ", fileMap.Keys.Where(k => !wanted.Contains(k)))}");
        }

        foreach (var file in spec.Files)
        {
            if (!fileMap.TryGetValue(file.Path, out var local) || !Path.IsPathRooted(local))
            {
                throw new ModelException(422, $"fileMap needs an absolute local path for '{file.Path}'");
            }

            var info = new FileInfo(local);
            if (!info.Exists)
            {
                throw new ModelException(422, $"'{local}' does not exist");
            }

            // An alternative (a remixed DiT) has its own size and hash: it is recorded as it is.
            if (info.Length != file.Bytes && !alternative.Contains(file.Path))
            {
                throw new ModelException(422, $"'{local}' is {info.Length} bytes, the manifest says {file.Bytes}");
            }

            paths[file.Path] = info.FullName;
        }

        return await StartTransferAsync(
            engineId, modelId, accountId, "model.import",
            async () => await PrepareRecordsAsync(engineId, spec, ModelSource.Imported, paths, ModelState.Verifying, ct),
            (records, progress, token) => VerifyImportedAsync(spec, records, alternative, progress, token),
            ct);
    }

    public async Task<string?> WriteModelsJsonAsync(string engineId, string modelId, CancellationToken ct)
    {
        var spec = Find(engineId, modelId);
        var (records, _) = await LoadAsync(ct);
        var ready = records.Where(r => r.EngineId == engineId && r.ModelId == modelId && r.State == ModelState.Ready).ToList();
        if (spec.Files.Any(f => ready.All(r => r.FilePath != f.Path)))
        {
            return null;
        }

        var dir = Path.Combine(options.Value.DataDir, "run");
        Directory.CreateDirectory(dir);
        var safeName = string.Concat($"models-{engineId}-{modelId}".Select(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '.' ? c : '_'));
        var target = Path.Combine(dir, safeName + ".json");
        var temp = target + ".tmp";
        await File.WriteAllTextAsync(temp, JsonSerializer.Serialize(ready.ToDictionary(r => r.FilePath, r => r.Path)), ct);
        File.Move(temp, target, overwrite: true);
        return target;
    }

    private ModelSpec Find(string engineId, string modelId) =>
        catalog.Find(engineId)?.Models.FirstOrDefault(m => m.Id == modelId)
        ?? throw new ModelException(404, $"unknown model {engineId}/{modelId}");

    private async Task<(List<ModelRecord> Records, HashSet<(string, string, string)> Accepted)> LoadAsync(CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var records = await db.Models.AsNoTracking().ToListAsync(ct);
        var accepted = (await db.LicenseAcceptances.Select(l => new { l.EngineId, l.ModelId, l.LicenseId }).Distinct().ToListAsync(ct))
            .Select(l => (l.EngineId, l.ModelId, l.LicenseId))
            .ToHashSet();
        return (records, accepted);
    }

    private static ModelStatus ToStatus(string engineId, ModelSpec spec, List<ModelRecord> records, HashSet<(string, string, string)> accepted)
    {
        var files = spec.Files.Select(f =>
        {
            var r = records.FirstOrDefault(x => x.EngineId == engineId && x.ModelId == spec.Id && x.FilePath == f.Path);
            return r is null
                ? new ModelFileStatus(f.Path, f.Bytes, 0, ModelState.Pending, null, null, null)
                : new ModelFileStatus(f.Path, f.Bytes, r.BytesDone, r.State, r.Source, r.Path, r.Error);
        }).ToList();

        var state = files.Any(f => f.State == ModelState.Failed) ? ModelState.Failed
            : files.Any(f => f.State == ModelState.Downloading) ? ModelState.Downloading
            : files.Any(f => f.State == ModelState.Verifying) ? ModelState.Verifying
            : files.All(f => f.State == ModelState.Ready) ? ModelState.Ready
            : ModelState.Pending;

        return new ModelStatus(
            engineId, spec.Id, spec.Repo, spec.Revision, spec.License.Id, spec.License.Url,
            accepted.Contains((engineId, spec.Id, spec.License.Id)), state, spec.Files.Sum(f => f.Bytes), files);
    }

    /// <summary>Claims the model, creates the task and records, then runs <paramref name="work"/> in the background.</summary>
    private async Task<Guid> StartTransferAsync(
        string engineId,
        string modelId,
        Guid accountId,
        string kind,
        Func<Task<List<ModelRecord>>> prepare,
        Func<List<ModelRecord>, ITaskProgress, CancellationToken, Task> work,
        CancellationToken ct)
    {
        var key = $"{engineId}/{modelId}";
        if (!_active.TryAdd(key, true))
        {
            throw new ModelException(409, $"{key} is already being downloaded or imported");
        }

        TaskInfo task;
        try
        {
            task = await tasks.CreateAsync(accountId, "core", kind, TaskPriority.Batch, ct);
            var records = await prepare();
            tasks.Run(task.Id, async (progress, token) =>
            {
                try
                {
                    await work(records, progress, token);
                    return null;
                }
                finally
                {
                    _active.TryRemove(key, out _);
                }
            });
        }
        catch
        {
            _active.TryRemove(key, out _);
            throw;
        }

        return task.Id;
    }

    private async Task<List<ModelRecord>> PrepareRecordsAsync(
        string engineId,
        ModelSpec spec,
        ModelSource source,
        Dictionary<string, string>? importedPaths,
        ModelState state,
        CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var existing = await db.Models.Where(m => m.EngineId == engineId && m.ModelId == spec.Id).ToListAsync(ct);
        var result = new List<ModelRecord>();
        foreach (var file in spec.Files)
        {
            var record = existing.FirstOrDefault(r => r.FilePath == file.Path);
            if (record is null)
            {
                record = new ModelRecord { EngineId = engineId, ModelId = spec.Id, FilePath = file.Path };
                db.Models.Add(record);
            }

            // A file that is already verified and still on disk is kept as it is when downloading.
            var keep = source == ModelSource.Downloaded && record.State == ModelState.Ready && File.Exists(record.Path);
            if (!keep)
            {
                record.Source = source;
                record.Path = importedPaths?[file.Path] ?? LocalPath(spec.Id, file.Path);
                var size = importedPaths is null ? file.Bytes : new FileInfo(importedPaths[file.Path]).Length;
                record.Bytes = size;
                record.BytesDone = source == ModelSource.Imported ? size : 0;
                record.Sha256 = file.Sha256;
                record.State = state;
                record.Error = null;
                record.VerifiedAt = null;
            }

            result.Add(record);
        }

        await db.SaveChangesAsync(ct);
        return result;
    }

    /// <summary>
    /// Engines read their files at <c>{modelsDir}/{model id}/{file path}</c>. An imported file stays where it is: a
    /// symbolic link at that place points to it. Without the right to create links the import still counts, but the
    /// engine will not find the file.
    /// </summary>
    private void LinkImported(ModelRecord record)
    {
        try
        {
            var link = LocalPath(record.ModelId, record.FilePath);
            if (string.Equals(link, record.Path, StringComparison.Ordinal))
            {
                return;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(link)!);
            if (new FileInfo(link).LinkTarget is not null)
            {
                File.Delete(link); // an earlier import; a real file is never replaced
            }
            else if (File.Exists(link))
            {
                logger.LogWarning("{Link} already holds a file; the import of {Target} is not linked", link, record.Path);
                return;
            }

            File.CreateSymbolicLink(link, record.Path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            logger.LogWarning(e, "cannot link imported file {File} into the models folder", record.FilePath);
        }
    }

    private string LocalPath(string modelId, string filePath)
    {
        var modelsDir = Path.GetFullPath(options.Value.ModelsDir!);
        var root = Path.GetFullPath(Path.Combine(modelsDir, modelId));
        var full = Path.GetFullPath(Path.Combine(root, filePath));
        if (!root.StartsWith(modelsDir + Path.DirectorySeparatorChar, StringComparison.Ordinal)
            || !full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.Ordinal))
        {
            throw new ModelException(422, $"unsafe model path '{modelId}/{filePath}'");
        }

        return full;
    }

    private async Task UpdateRecordAsync(Guid id, Action<ModelRecord> mutate)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var record = await db.Models.FirstAsync(m => m.Id == id);
        mutate(record);
        await db.SaveChangesAsync();
    }

    private async Task DownloadAsync(ModelSpec spec, List<ModelRecord> records, ITaskProgress progress, CancellationToken ct)
    {
        var total = spec.Files.Sum(f => f.Bytes);
        long doneBefore = 0;
        foreach (var file in spec.Files)
        {
            var record = records.First(r => r.FilePath == file.Path);
            if (record.State != ModelState.Ready)
            {
                try
                {
                    await DownloadFileAsync(spec, file, record, doneBefore, total, progress, ct);
                }
                catch (Exception e)
                {
                    var message = e is OperationCanceledException ? "cancelled" : e.Message;
                    await UpdateRecordAsync(record.Id, r =>
                    {
                        r.State = ModelState.Failed;
                        r.Error = message;
                    });
                    throw;
                }
            }

            doneBefore += file.Bytes;
            await progress.ReportAsync(doneBefore, total, "download");
        }
    }

    private async Task DownloadFileAsync(
        ModelSpec spec,
        ModelFile file,
        ModelRecord record,
        long doneBefore,
        long total,
        ITaskProgress progress,
        CancellationToken ct)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(record.Path)!);
        var part = record.Path + ".part";
        await UpdateRecordAsync(record.Id, r => r.State = ModelState.Downloading);

        var have = File.Exists(part) ? new FileInfo(part).Length : 0;
        if (have > file.Bytes)
        {
            File.Delete(part);
            have = 0;
        }

        if (have < file.Bytes)
        {
            have = await FetchAsync(spec, file, record, part, have, doneBefore, total, progress, ct);
            if (have != file.Bytes)
            {
                throw new IOException($"incomplete download of '{file.Path}': {have} of {file.Bytes} bytes");
            }
        }

        await UpdateRecordAsync(record.Id, r => r.State = ModelState.Verifying);
        var hash = await HashAsync(part, done => progress.ReportAsync(doneBefore + done, total, "verify"), ct);
        if (!hash.Equals(file.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            File.Delete(part);
            throw new InvalidDataException($"sha256 mismatch for '{file.Path}': expected {file.Sha256}, got {hash}");
        }

        File.Move(part, record.Path, overwrite: true);
        var verifiedAt = time.GetUtcNow();
        await UpdateRecordAsync(record.Id, r =>
        {
            r.State = ModelState.Ready;
            r.BytesDone = file.Bytes;
            r.VerifiedAt = verifiedAt;
            r.Error = null;
        });
    }

    /// <summary>Appends to <paramref name="part"/> from byte <paramref name="have"/>; returns the new length.</summary>
    private async Task<long> FetchAsync(
        ModelSpec spec,
        ModelFile file,
        ModelRecord record,
        string part,
        long have,
        long doneBefore,
        long total,
        ITaskProgress progress,
        CancellationToken ct)
    {
        var url = $"{options.Value.HfBaseUrl}/{spec.Repo}/resolve/{Uri.EscapeDataString(spec.Revision)}/{string.Join('/', file.Path.Split('/').Select(Uri.EscapeDataString))}";
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        if (!string.IsNullOrEmpty(options.Value.HfToken))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", options.Value.HfToken);
        }

        if (have > 0)
        {
            request.Headers.Range = new RangeHeaderValue(have, null);
        }

        using var response = await httpFactory.CreateClient(ModelStoreExtensions.HttpClientName)
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
        if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && have > 0)
        {
            File.Delete(part);
            return await FetchAsync(spec, file, record, part, 0, doneBefore, total, progress, ct);
        }

        response.EnsureSuccessStatusCode();

        // 200 to a Range request: the server ignored it and sends the whole file again.
        var append = have > 0 && response.StatusCode == HttpStatusCode.PartialContent;
        if (!append)
        {
            have = 0;
        }

        await using var body = await response.Content.ReadAsStreamAsync(ct);
        await using var output = new FileStream(part, append ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.Read, BufferSize, useAsync: true);
        var buffer = new byte[BufferSize];
        var clock = Stopwatch.StartNew();
        var lastReport = TimeSpan.Zero;
        int read;
        while ((read = await body.ReadAsync(buffer, ct)) > 0)
        {
            await output.WriteAsync(buffer.AsMemory(0, read), ct);
            have += read;
            if (clock.Elapsed - lastReport >= ProgressInterval)
            {
                lastReport = clock.Elapsed;
                var done = have;
                await UpdateRecordAsync(record.Id, r => r.BytesDone = done);
                await progress.ReportAsync(doneBefore + done, total, "download");
            }
        }

        return have;
    }

    private async Task VerifyImportedAsync(ModelSpec spec, List<ModelRecord> records, HashSet<string> alternative, ITaskProgress progress, CancellationToken ct)
    {
        var total = spec.Files.Sum(f => f.Bytes);
        long doneBefore = 0;
        var failures = new List<string>();
        foreach (var file in spec.Files)
        {
            var record = records.First(r => r.FilePath == file.Path);
            var hash = await HashAsync(record.Path, done => progress.ReportAsync(doneBefore + done, total, "verify"), ct);
            var isAlternative = alternative.Contains(file.Path);
            var ok = isAlternative || hash.Equals(file.Sha256, StringComparison.OrdinalIgnoreCase);
            var verifiedAt = time.GetUtcNow();
            if (ok)
            {
                LinkImported(record);
            }

            await UpdateRecordAsync(record.Id, r =>
            {
                if (isAlternative)
                {
                    r.Sha256 = hash;
                }

                r.State = ok ? ModelState.Ready : ModelState.Failed;
                r.Error = ok ? null : $"sha256 mismatch: expected {file.Sha256}, got {hash}";
                r.VerifiedAt = ok ? verifiedAt : null;
            });
            if (!ok)
            {
                failures.Add(file.Path);
            }

            doneBefore += file.Bytes;
        }

        if (failures.Count > 0)
        {
            throw new InvalidDataException($"sha256 mismatch for {string.Join(", ", failures)}");
        }
    }

    private static async Task<string> HashAsync(string path, Func<long, Task> report, CancellationToken ct)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        await using var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, useAsync: true);
        var buffer = new byte[BufferSize];
        var clock = Stopwatch.StartNew();
        var lastReport = TimeSpan.Zero;
        long done = 0;
        int read;
        while ((read = await input.ReadAsync(buffer, ct)) > 0)
        {
            sha.AppendData(buffer, 0, read);
            done += read;
            if (clock.Elapsed - lastReport >= ProgressInterval)
            {
                lastReport = clock.Elapsed;
                await report(done);
            }
        }

        return Convert.ToHexStringLower(sha.GetHashAndReset());
    }
}
