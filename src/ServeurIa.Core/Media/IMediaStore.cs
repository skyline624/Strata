using ServeurIa.Core.Access;

namespace ServeurIa.Core.Media;

public enum MediaKind
{
    Video,
    Image,
    Audio,
    Model,
}

/// <summary>
/// A file of the shared library (Video and Image modules), content-addressed under
/// <c>{DataDir}/media/library/&lt;sha256[0..2]&gt;/&lt;sha256&gt;.&lt;ext&gt;</c>. The file is shared by the accounts that hold the same
/// bytes; each account owns its row (one row per account and content).
/// </summary>
public sealed class MediaAsset : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Sha256 { get; set; } = "";

    public MediaKind Kind { get; set; }

    public string MimeType { get; set; } = "";

    public long Bytes { get; set; }

    public int? Width { get; set; }

    public int? Height { get; set; }

    public double? DurationSeconds { get; set; }

    public string? OriginalName { get; set; }

    public DateTimeOffset CreatedAt { get; set; }
}

/// <summary>HTTP-like status: 400 bad input, 413 too large, 415 unsupported or unreadable file, 404 unknown.</summary>
public sealed class MediaException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

/// <summary>
/// The library. Every method takes the account explicitly, so it works the same from a request and from a background task.
/// Rows are read through <c>BrainDbContext</c> (<c>Set&lt;MediaAsset&gt;()</c>, filtered to the current account in a request).
/// </summary>
public interface IMediaStore
{
    public const long MaxUploadBytes = 2L << 30;

    /// <summary>Imports an upload. Returns the row and whether it is new (false: the account already had these bytes).</summary>
    /// <exception cref="MediaException">Unsupported type (415), not really media (415), too large (413).</exception>
    Task<(MediaAsset Media, bool Created)> ImportAsync(Guid accountId, Stream content, string? originalName, CancellationToken ct);

    /// <summary>Imports a file a worker wrote: moved into the library, or deleted when the account already has it.</summary>
    Task<MediaAsset> ImportFileAsync(Guid accountId, string path, string? originalName, CancellationToken ct);

    /// <summary>The row of an account (null when it has none with this id), whatever the current account.</summary>
    Task<MediaAsset?> FindAsync(Guid accountId, Guid id, CancellationToken ct);

    /// <summary>Deletes the row, and the files when no account holds these bytes any more. Callers check <see cref="IMediaUsage"/> first.</summary>
    Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct);

    /// <summary>Absolute path of the file (what an engine is given).</summary>
    string PathOf(MediaAsset media);

    /// <summary>A path where a worker (an engine, ffmpeg) writes a file before it is imported; on the volume shared with engines.</summary>
    string NewScratchPath(string extension);

    /// <summary>The first-frame JPEG, made on demand when needed. Null for audio, or when ffmpeg fails or is missing.</summary>
    Task<string?> EnsureThumbnailAsync(MediaAsset media, CancellationToken ct);

    /// <summary>A grid of 12 numbered frames spread over a video, cached. Null for images and audio.</summary>
    Task<string?> EnsureSheetAsync(MediaAsset media, CancellationToken ct);
}

/// <summary>A module registers one to say that it still uses a library file, which then cannot be deleted.</summary>
public interface IMediaUsage
{
    Task<bool> IsUsedAsync(Guid accountId, Guid mediaId, CancellationToken ct);
}
