using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

public static class LoraEndpoints
{
    private const string Extension = ".safetensors";

    public static void MapLoraEndpoints(this RouteGroupBuilder video)
    {
        var group = video.MapGroup("/loras");

        group.MapGet("/", async (BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, CancellationToken ct) =>
        {
            var dir = UploadDir(brain.Value, current.AccountId!.Value);
            return (await db.Set<Lora>().OrderBy(l => l.Name).ToListAsync(ct)).Select(l => Views.ToDto(l, dir));
        });

        // The file stays where it is: only its path is kept. A path on the server is the admin's to give; others upload.
        group.MapPost("/import", async (ImportLoraBody body, BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, ITaskService tasks, IServiceScopeFactory scopes, CancellationToken ct) =>
        {
            if (current.Role != AccountRole.Admin)
            {
                return Results.Problem(statusCode: 403, title: "Only an administrator can import a file by its path on the server. Upload it instead.");
            }

            if (string.IsNullOrWhiteSpace(body.Path) || !Path.IsPathFullyQualified(body.Path) || !body.Path.EndsWith(Extension, StringComparison.OrdinalIgnoreCase))
            {
                throw new VideoException(400, $"'path' must be the absolute path of a {Extension} file.");
            }

            if (!File.Exists(body.Path))
            {
                throw new VideoException(404, "File not found on the server.");
            }

            var accountId = current.AccountId!.Value;
            var lora = await AddAsync(db, accountId, body.Name, body.BaseModel, body.Path, new FileInfo(body.Path).Length, "", body.Card, ct);

            // The hash of a multi-gigabyte file takes a while: a task fills it in.
            var task = await tasks.CreateAsync(accountId, VideoModels.Module, "lora-hash", TaskPriority.Batch, ct);
            tasks.Run(task.Id, async (progress, token) =>
            {
                await progress.ReportAsync(0, 1, "hash");
                string sha;
                await using (var file = File.OpenRead(lora.Path))
                {
                    sha = Convert.ToHexStringLower(await SHA256.HashDataAsync(file, token));
                }

                await using var scope = scopes.CreateAsyncScope();
                await scope.ServiceProvider.GetRequiredService<BrainDbContext>().Set<Lora>().IgnoreQueryFilters()
                    .Where(l => l.Id == lora.Id)
                    .ExecuteUpdateAsync(s => s.SetProperty(l => l.Sha256, sha), token);
                await progress.ReportAsync(1, 1, "done");
                return JsonSerializer.Serialize(new { loraId = lora.Id, sha256 = sha }, Views.Json);
            });
            return Results.Created($"/api/video/loras/{lora.Id}", new { lora = Views.ToDto(lora, UploadDir(brain.Value, accountId)), taskId = task.Id });
        });

        group.MapPost("/", async (HttpRequest request, BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, CancellationToken ct) =>
        {
            var form = await VideoErrors.ReadFormAsync(request, IMediaStore.MaxUploadBytes, ct);
            if (form.Files.GetFile("file") is not { Length: > 0 } file || !file.FileName.EndsWith(Extension, StringComparison.OrdinalIgnoreCase))
            {
                throw new VideoException(400, $"The 'file' part must be a {Extension} file.");
            }

            JsonElement? card = form["card"].ToString() is { Length: > 0 } text ? ParseCard(text) : null;
            var accountId = current.AccountId!.Value;
            var dir = UploadDir(brain.Value, accountId);
            Directory.CreateDirectory(dir);
            var path = Path.Combine(dir, Guid.NewGuid().ToString("N") + Extension);
            string sha;
            try
            {
                await using (var source = file.OpenReadStream())
                await using (var target = File.Create(path))
                using (var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256))
                {
                    var buffer = new byte[1 << 20];
                    int read;
                    while ((read = await source.ReadAsync(buffer, ct)) > 0)
                    {
                        hash.AppendData(buffer, 0, read);
                        await target.WriteAsync(buffer.AsMemory(0, read), ct);
                    }

                    sha = Convert.ToHexStringLower(hash.GetHashAndReset());
                }

                var name = form["name"].ToString() is { Length: > 0 } given ? given : Path.GetFileNameWithoutExtension(file.FileName);
                var lora = await AddAsync(db, accountId, name, form["baseModel"], path, file.Length, sha, card, ct);
                return Results.Created($"/api/video/loras/{lora.Id}", Views.ToDto(lora, dir));
            }
            catch
            {
                File.Delete(path);
                throw;
            }
        });

        group.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, CancellationToken ct) =>
        {
            if (await db.Set<Lora>().FirstOrDefaultAsync(l => l.Id == id, ct) is not { } lora)
            {
                return SequenceEndpoints.NotFound();
            }

            db.Remove(lora);
            await db.SaveChangesAsync(ct);
            // An imported file is not ours to delete; an uploaded one is.
            if (lora.Path.StartsWith(UploadDir(brain.Value, current.AccountId!.Value), StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(lora.Path);
            }

            return Results.NoContent();
        });
    }

    /// <summary>Where the LoRA files an account uploaded live.</summary>
    public static string UploadDir(BrainOptions brain, Guid accountId) => Path.Combine(brain.DataDir, "media", "video-loras", accountId.ToString("N"));

    private static async Task<Lora> AddAsync(BrainDbContext db, Guid accountId, string? name, string? baseModel, string path, long bytes, string sha, JsonElement? card, CancellationToken ct)
    {
        var clean = string.IsNullOrWhiteSpace(name) ? Path.GetFileNameWithoutExtension(path) : name.Trim();
        if (await db.Set<Lora>().AnyAsync(l => l.Name == clean, ct))
        {
            throw new VideoException(409, $"A LoRA named '{clean}' already exists.");
        }

        if (card is { ValueKind: not JsonValueKind.Object })
        {
            throw new VideoException(400, "'card' must be a JSON object.");
        }

        var lora = new Lora
        {
            AccountId = accountId,
            Name = clean,
            BaseModel = baseModel?.Trim() ?? "",
            Path = path,
            Bytes = bytes,
            Sha256 = sha,
            CardJson = card is { } c ? c.GetRawText() : "{}",
            CreatedAt = DateTimeOffset.UtcNow,
        };
        db.Add(lora);
        await db.SaveChangesAsync(ct);
        return lora;
    }

    private static JsonElement ParseCard(string text)
    {
        try
        {
            return JsonDocument.Parse(text).RootElement.Clone();
        }
        catch (JsonException)
        {
            throw new VideoException(400, "'card' is not valid JSON.");
        }
    }
}
