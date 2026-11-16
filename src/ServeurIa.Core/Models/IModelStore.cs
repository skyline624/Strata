using ServeurIa.Core.Domain;

namespace ServeurIa.Core.Models;

public sealed record ModelFileStatus(string Path, long Bytes, long BytesDone, ModelState State, ModelSource? Source, string? LocalPath, string? Error);

public sealed record ModelStatus(
    string EngineId,
    string ModelId,
    string Repo,
    string Revision,
    string LicenseId,
    string? LicenseUrl,
    bool LicenseAccepted,
    ModelState State,
    long TotalBytes,
    IReadOnlyList<ModelFileStatus> Files);

public sealed class ModelException(int status, string message) : Exception(message)
{
    /// <summary>HTTP-like status: 404 unknown model, 409 licence not accepted or busy, 422 invalid import.</summary>
    public int Status { get; } = status;
}

/// <summary>Models declared in engine manifests: licences, downloads and local imports.</summary>
public interface IModelStore
{
    Task<IReadOnlyList<ModelStatus>> ListAsync(CancellationToken ct);

    Task<ModelStatus> AcceptLicenseAsync(string engineId, string modelId, Guid accountId, CancellationToken ct);

    /// <summary>Starts a background download task; throws <see cref="ModelException"/> (409) without an accepted licence.</summary>
    Task<Guid> StartDownloadAsync(string engineId, string modelId, Guid accountId, CancellationToken ct);

    /// <summary>
    /// Registers existing local files without copying them (sizes checked now), then hashes them in a
    /// background task. <paramref name="fileMap"/> maps manifest file path to local path. A path listed in
    /// <paramref name="alternatives"/> is an alternative file (e.g. a remixed DiT): its size and hash are not those
    /// of the manifest and are recorded as they are.
    /// </summary>
    Task<Guid> ImportAsync(string engineId, string modelId, IReadOnlyDictionary<string, string> fileMap, IReadOnlyCollection<string>? alternatives, Guid accountId, CancellationToken ct);

    /// <summary>
    /// Writes a JSON file mapping manifest file path to absolute local path and returns its path
    /// (for the engine env <c>SERVEURIA_MODELS_JSON</c>); null when the model is not Ready.
    /// </summary>
    Task<string?> WriteModelsJsonAsync(string engineId, string modelId, CancellationToken ct);
}
