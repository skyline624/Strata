using System.ComponentModel;
using System.Globalization;
using System.Security.Cryptography;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Infrastructure.Media;

/// <summary>The file types the library accepts, and the extension each one is stored under.</summary>
public static class MediaTypes
{
    private static readonly Dictionary<string, (MediaKind Kind, string Mime)> ByExtension = new(StringComparer.OrdinalIgnoreCase)
    {
        [".mp4"] = (MediaKind.Video, "video/mp4"),
        [".glb"] = (MediaKind.Model, "model/gltf-binary"),
        [".m4v"] = (MediaKind.Video, "video/mp4"),
        [".mov"] = (MediaKind.Video, "video/quicktime"),
        [".webm"] = (MediaKind.Video, "video/webm"),
        [".mkv"] = (MediaKind.Video, "video/x-matroska"),
        [".png"] = (MediaKind.Image, "image/png"),
        [".jpg"] = (MediaKind.Image, "image/jpeg"),
        [".jpeg"] = (MediaKind.Image, "image/jpeg"),
        [".webp"] = (MediaKind.Image, "image/webp"),
        [".mp3"] = (MediaKind.Audio, "audio/mpeg"),
        [".wav"] = (MediaKind.Audio, "audio/wav"),
        [".flac"] = (MediaKind.Audio, "audio/flac"),
        [".ogg"] = (MediaKind.Audio, "audio/ogg"),
        [".m4a"] = (MediaKind.Audio, "audio/mp4"),
        [".aac"] = (MediaKind.Audio, "audio/aac"),
    };

    private static readonly Dictionary<string, string> ExtensionByMime = ByExtension
        .GroupBy(p => p.Value.Mime)
        .ToDictionary(g => g.Key, g => g.First().Key);

    public static string Supported => string.Join(", ", ByExtension.Keys.Order());

    public static bool TryFromFileName(string? fileName, out MediaKind kind, out string mime)
    {
        var found = ByExtension.TryGetValue(Path.GetExtension(fileName ?? ""), out var type);
        (kind, mime) = found ? type : default;
        return found;
    }

    public static string Extension(string mime) => ExtensionByMime[mime];
}

public static class MediaLibraryExtensions
{
    /// <summary>The shared library: <see cref="IMediaStore"/> and the ffmpeg runner (configuration section <c>Media</c>).</summary>
    public static IServiceCollection AddMediaLibrary(this IServiceCollection services, IConfiguration configuration)
    {
        services.AddPersistence();
        services.AddOptions<MediaOptions>().Bind(configuration.GetSection("Media"));
        services.TryAddSingleton<Ffmpeg>();
        services.TryAddSingleton<IMediaStore, MediaStore>();
        return services;
    }
}

/// <summary>The library on disk (<c>{DataDir}/media/library</c>) and in the database (<c>MediaAssets</c>).</summary>
public sealed class MediaStore(IServiceScopeFactory scopes, IOptions<BrainOptions> brain, Ffmpeg ffmpeg, TimeProvider time) : IMediaStore
{
    private string Root => Path.Combine(brain.Value.DataDir, "media", "library");

    public string NewScratchPath(string extension)
    {
        var dir = Path.Combine(Root, "tmp");
        Directory.CreateDirectory(dir);
        return Path.Combine(dir, Guid.NewGuid().ToString("N") + extension);
    }

    public string PathOf(MediaAsset media) =>
        Path.Combine(Root, media.Sha256[..2], media.Sha256 + MediaTypes.Extension(media.MimeType));

    private string ThumbnailPath(MediaAsset media) => Path.ChangeExtension(PathOf(media), ".thumb.jpg");

    private string SheetPath(MediaAsset media) => Path.ChangeExtension(PathOf(media), ".sheet.jpg");

    public async Task<(MediaAsset Media, bool Created)> ImportAsync(Guid accountId, Stream content, string? originalName, CancellationToken ct)
    {
        if (!MediaTypes.TryFromFileName(originalName, out _, out var mime))
        {
            throw new MediaException(415, $"Unsupported file type. Use one of: {MediaTypes.Supported}.");
        }

        var scratch = NewScratchPath(MediaTypes.Extension(mime));
        try
        {
            string sha;
            long bytes;
            await using (var file = File.Create(scratch))
            {
                (sha, bytes) = await CopyAndHashAsync(content, file, ct);
            }

            return await CommitAsync(accountId, scratch, sha, bytes, originalName, ct);
        }
        finally
        {
            TryDelete(scratch);
        }
    }

    public async Task<MediaAsset> ImportFileAsync(Guid accountId, string path, string? originalName, CancellationToken ct)
    {
        try
        {
            string sha;
            await using (var file = File.OpenRead(path))
            {
                sha = Convert.ToHexStringLower(await SHA256.HashDataAsync(file, ct));
            }

            return (await CommitAsync(accountId, path, sha, new FileInfo(path).Length, originalName, ct)).Media;
        }
        finally
        {
            TryDelete(path);
        }
    }

    public async Task<MediaAsset?> FindAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        return await db.Set<MediaAsset>().IgnoreQueryFilters().FirstOrDefaultAsync(m => m.Id == id && m.AccountId == accountId, ct);
    }

    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var media = await db.Set<MediaAsset>().IgnoreQueryFilters().FirstOrDefaultAsync(m => m.Id == id && m.AccountId == accountId, ct);
        if (media is null)
        {
            return;
        }

        db.Remove(media);
        await db.SaveChangesAsync(ct);
        if (!await db.Set<MediaAsset>().IgnoreQueryFilters().AnyAsync(m => m.Sha256 == media.Sha256, ct))
        {
            TryDelete(PathOf(media));
            TryDelete(ThumbnailPath(media));
            TryDelete(SheetPath(media));
        }
    }

    public async Task<string?> EnsureThumbnailAsync(MediaAsset media, CancellationToken ct)
    {
        if (media.Kind is MediaKind.Audio or MediaKind.Model)
        {
            return null;
        }

        var thumbnail = ThumbnailPath(media);
        if (File.Exists(thumbnail))
        {
            return thumbnail;
        }

        return await TryAsync(() => ffmpeg.RunAsync(["-i", PathOf(media), "-frames:v", "1", "-vf", "scale='min(480,iw)':-2", "-q:v", "4", thumbnail], ct)) ? thumbnail : null;
    }

    public async Task<string?> EnsureSheetAsync(MediaAsset media, CancellationToken ct)
    {
        if (media.Kind != MediaKind.Video || media.DurationSeconds is not > 0)
        {
            return null;
        }

        var sheet = SheetPath(media);
        if (File.Exists(sheet))
        {
            return sheet;
        }

        const int Frames = 12;
        var rate = (Frames / media.DurationSeconds.Value).ToString("0.######", CultureInfo.InvariantCulture);
        string[] Args(bool numbered) =>
        [
            "-i", PathOf(media),
            "-vf", $"fps={rate},scale=320:-2" + (numbered ? ",drawtext=text='%{eif\\:n+1\\:d}':fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6:x=6:y=6" : "") + ",tile=4x3",
            "-frames:v", "1", "-q:v", "3", sheet,
        ];

        // shortcut: a drawtext that cannot find a font on a minimal ffmpeg build makes the grid without numbers; upgrade by shipping a font.
        return await TryAsync(() => ffmpeg.RunAsync(Args(true), ct)) || await TryAsync(() => ffmpeg.RunAsync(Args(false), ct)) ? sheet : null;
    }

    private async Task<(MediaAsset Media, bool Created)> CommitAsync(Guid accountId, string path, string sha, long bytes, string? originalName, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var existing = await db.Set<MediaAsset>().IgnoreQueryFilters().FirstOrDefaultAsync(m => m.AccountId == accountId && m.Sha256 == sha, ct);
        if (existing is not null)
        {
            return (existing, false);
        }

        // The extension names the type; the probe checks the bytes really are that kind of media.
        _ = MediaTypes.TryFromFileName(originalName ?? path, out var kind, out var mime);
        MediaProbe? probe;
        try
        {
            if (kind == MediaKind.Model) GlbFile.Validate(path);
            probe = kind == MediaKind.Model ? null : await ffmpeg.ProbeAsync(path, ct);
        }
        catch (InvalidDataException)
        {
            throw new MediaException(415, "The file is not readable media.");
        }

        if (probe is not null && !(kind switch
        {
            MediaKind.Video => probe.HasVideo,
            MediaKind.Image => probe.HasVideo,
            _ => probe.HasAudio,
        }))
        {
            throw new MediaException(415, $"The file does not contain {kind.ToString().ToLowerInvariant()} data.");
        }

        var media = new MediaAsset
        {
            AccountId = accountId,
            Sha256 = sha,
            Kind = kind,
            MimeType = mime,
            Bytes = bytes,
            Width = probe?.Width,
            Height = probe?.Height,
            DurationSeconds = kind == MediaKind.Image ? null : probe?.DurationSeconds,
            OriginalName = originalName is { Length: > 0 } ? Path.GetFileName(originalName) : null,
            CreatedAt = time.GetUtcNow(),
        };
        var target = PathOf(media);
        if (!File.Exists(target))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Move(path, target);
        }

        db.Add(media);
        await db.SaveChangesAsync(ct);
        await EnsureThumbnailAsync(media, ct);
        return (media, true);
    }

    private static async Task<(string Sha, long Bytes)> CopyAndHashAsync(Stream source, Stream target, CancellationToken ct)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[1 << 20];
        long total = 0;
        int read;
        while ((read = await source.ReadAsync(buffer, ct)) > 0)
        {
            total += read;
            if (total > IMediaStore.MaxUploadBytes)
            {
                throw new MediaException(413, "The file is larger than 2 GiB.");
            }

            hash.AppendData(buffer, 0, read);
            await target.WriteAsync(buffer.AsMemory(0, read), ct);
        }

        return (Convert.ToHexStringLower(hash.GetHashAndReset()), total);
    }

    /// <summary>Runs a best-effort ffmpeg step: false when ffmpeg is missing or fails (a thumbnail is not worth failing an import).</summary>
    private static async Task<bool> TryAsync(Func<Task> step)
    {
        try
        {
            await step();
            return true;
        }
        catch (Exception e) when (e is InvalidOperationException or Win32Exception or IOException)
        {
            return false;
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
            // Best effort: a leftover scratch file is harmless.
        }
    }
}
