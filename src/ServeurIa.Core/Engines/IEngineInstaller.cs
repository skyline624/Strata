namespace ServeurIa.Core.Engines;

/// <summary>
/// Where to take an engine artifact from. Without <paramref name="Artifact"/> the release asset
/// <c>{id}-{version}-linux-x64.tar.gz</c> is downloaded; without <paramref name="Sha256"/> the checksum comes from
/// the <c>.sha256</c> file next to the artifact.
/// </summary>
public sealed record EngineInstallRequest(string? Artifact = null, string? Sha256 = null);

/// <summary><c>Status</c> is HTTP-like: 404 unknown engine, 409 already installed or busy, 422 invalid request.</summary>
public sealed class EngineInstallException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>Turns an engine artifact (a verified tarball) into an installed engine under <c>EnginesDir/{id}/{version}</c>.</summary>
public interface IEngineInstaller
{
    /// <summary>Validates the request and starts the install as a background task; returns the task id.</summary>
    Task<Guid> StartAsync(string engineId, EngineInstallRequest request, Guid accountId, CancellationToken ct);
}
