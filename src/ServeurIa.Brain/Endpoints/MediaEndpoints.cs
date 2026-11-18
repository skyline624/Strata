using Microsoft.AspNetCore.Http.Features;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record MediaView(
    Guid Id,
    string Kind,
    string MimeType,
    long Bytes,
    string Sha256,
    int? Width,
    int? Height,
    double? DurationSeconds,
    string? OriginalName,
    DateTimeOffset CreatedAt,
    string Url,
    string? ThumbnailUrl,
    string? SheetUrl)
{
    public static MediaView From(MediaAsset m) => new(
        m.Id,
        m.Kind.ToString().ToLowerInvariant(),
        m.MimeType,
        m.Bytes,
        m.Sha256,
        m.Width,
        m.Height,
        m.DurationSeconds,
        m.OriginalName,
        m.CreatedAt,
        $"/api/media/{m.Id}",
        m.Kind is MediaKind.Audio or MediaKind.Model ? null : $"/api/media/{m.Id}/thumbnail",
        m.Kind == MediaKind.Video ? $"/api/media/{m.Id}/sheet" : null);
}

/// <summary>
/// The media library shared by the Video and Image modules: uploads, listing, streaming with HTTP Range, thumbnails, contact
/// sheets, deletion of unused files. Every account sees only its own files.
/// </summary>
public static class MediaEndpoints
{
    public static RouteGroupBuilder MapMediaEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/media").WithTags("Media").RequireMediaAccess();
        MediaGroupEndpoints.Map(group);
        group.AddEndpointFilter(async (context, next) =>
        {
            try
            {
                return await next(context);
            }
            catch (MediaException e)
            {
                return Results.Problem(statusCode: e.Status, title: e.Message);
            }
        });

        group.MapPost("/", Upload);

        group.MapGet("/", async (string? kind, string? q, int? limit, int? offset, BrainDbContext db, CancellationToken ct) =>
        {
            var rows = db.Set<MediaAsset>().AsQueryable();
            if (kind is { Length: > 0 })
            {
                var parsed = Enum.TryParse<MediaKind>(kind, ignoreCase: true, out var k) && Enum.IsDefined(k) ? k : throw new MediaException(400, "Unknown kind. Use video, image, audio or model.");
                rows = rows.Where(m => m.Kind == parsed);
            }

            if (q is { Length: > 0 })
            {
                rows = rows.Where(m => m.OriginalName != null && m.OriginalName.Contains(q));
            }

            var page = rows.OrderByDescending(m => m.CreatedAt).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200));
            return (await page.ToListAsync(ct)).Select(MediaView.From);
        });

        group.MapGet("/{id:guid}/info", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<MediaAsset>().FirstOrDefaultAsync(m => m.Id == id, ct) is { } m ? Results.Ok(MediaView.From(m)) : NotFound());

        // The file itself, with HTTP Range so a player can seek.
        group.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, IMediaStore store, CancellationToken ct) =>
            await db.Set<MediaAsset>().FirstOrDefaultAsync(m => m.Id == id, ct) is { } m && File.Exists(store.PathOf(m))
                ? Results.File(store.PathOf(m), m.MimeType, enableRangeProcessing: true)
                : NotFound());

        group.MapGet("/{id:guid}/thumbnail", async (Guid id, BrainDbContext db, IMediaStore store, CancellationToken ct) =>
            await db.Set<MediaAsset>().FirstOrDefaultAsync(m => m.Id == id, ct) is { } m && await store.EnsureThumbnailAsync(m, ct) is { } thumbnail
                ? Results.File(thumbnail, "image/jpeg")
                : NotFound());

        group.MapGet("/{id:guid}/sheet", async (Guid id, BrainDbContext db, IMediaStore store, CancellationToken ct) =>
            await db.Set<MediaAsset>().FirstOrDefaultAsync(m => m.Id == id, ct) is { } m && await store.EnsureSheetAsync(m, ct) is { } sheet
                ? Results.File(sheet, "image/jpeg")
                : NotFound());

        group.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, IMediaStore store, IEnumerable<IMediaUsage> usages, ICurrentAccount current, CancellationToken ct) =>
        {
            if (await db.Set<MediaAsset>().FirstOrDefaultAsync(m => m.Id == id, ct) is null)
            {
                return NotFound();
            }

            var accountId = current.AccountId!.Value;
            foreach (var usage in usages)
            {
                if (await usage.IsUsedAsync(accountId, id, ct))
                {
                    throw new MediaException(409, "This media is used by a sequence, a montage or an image. Delete those first.");
                }
            }

            await store.DeleteAsync(accountId, id, ct);
            return Results.NoContent();
        });

        return api;
    }

    private static async Task<IResult> Upload(HttpRequest request, ICurrentAccount current, IMediaStore store, CancellationToken ct)
    {
        // Kestrel caps request bodies at 30 MB, so the limit is raised first (the feature is absent or read-only under TestServer).
        if (request.HttpContext.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } feature)
        {
            feature.MaxRequestBodySize = IMediaStore.MaxUploadBytes;
        }

        if (!request.HasFormContentType)
        {
            throw new MediaException(400, "Send the request as multipart/form-data.");
        }

        IFormCollection form;
        try
        {
            form = await request.ReadFormAsync(ct);
        }
        catch (InvalidDataException ex)
        {
            throw new MediaException(400, $"The multipart body is malformed: {ex.Message}");
        }

        if (form.Files.GetFile("file") is not { Length: > 0 } file)
        {
            throw new MediaException(400, "The 'file' part is missing or empty.");
        }

        await using var content = file.OpenReadStream();
        var (media, created) = await store.ImportAsync(current.AccountId!.Value, content, file.FileName, ct);
        return Results.Json(MediaView.From(media), statusCode: created ? StatusCodes.Status201Created : StatusCodes.Status200OK);
    }

    private static IResult NotFound() => Results.Problem(statusCode: 404, title: "Not found");
}
