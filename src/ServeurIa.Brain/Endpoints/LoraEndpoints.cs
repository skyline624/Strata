using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record ImportLoraBody(string? Name, string? BaseModel, string? Path, JsonElement? Card);

/// <summary><c>card</c> holds <c>step</c>, <c>recommendedWeight</c> and <c>note</c> (the keys the console reads) next to any free key.</summary>
public sealed record LoraDto(Guid Id, string Name, string BaseModel, long Bytes, string Sha256, JsonElement Card, string Source, DateTimeOffset CreatedAt)
{
    public static LoraDto From(Lora l, string uploadDir) => new(
        l.Id,
        l.Name,
        l.BaseModel,
        l.Bytes,
        l.Sha256,
        JsonSerializer.Deserialize<JsonElement>(l.CardJson),
        l.Path.StartsWith(uploadDir, StringComparison.OrdinalIgnoreCase) ? "uploaded" : "imported",
        l.CreatedAt);
}

/// <summary>
/// The LoRA store shared by the Video and Image modules, under <c>/api/loras</c> (same access as the media library).
/// A LoRA is a <c>.safetensors</c> file that stays where it is (imported by an admin) or is uploaded.
/// </summary>
public static partial class LoraEndpoints
{
    private const string Extension = ".safetensors";

    public static RouteGroupBuilder MapLoraEndpoints(this RouteGroupBuilder api)
    {
        var group = api.MapGroup("/loras").WithTags("Loras").RequireMediaAccess();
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

        group.MapGet("/", async (BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, CancellationToken ct) =>
        {
            var dir = UploadDir(brain.Value, current.AccountId!.Value);
            return (await db.Set<Lora>().OrderBy(l => l.Name).ToListAsync(ct)).Select(l => LoraDto.From(l, dir));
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
                throw new MediaException(400, $"'path' must be the absolute path of a {Extension} file.");
            }

            if (!File.Exists(body.Path))
            {
                throw new MediaException(404, "File not found on the server.");
            }

            var accountId = current.AccountId!.Value;
            var lora = await AddAsync(db, accountId, body.Name, body.BaseModel, body.Path, new FileInfo(body.Path).Length, "", body.Card, ct);

            // The hash of a multi-gigabyte file takes a while: a task fills it in.
            var task = await tasks.CreateAsync(accountId, "media", "lora-hash", TaskPriority.Batch, ct);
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
                return JsonSerializer.Serialize(new { loraId = lora.Id, sha256 = sha }, JsonSerializerOptions.Web);
            });
            return Results.Created($"/api/loras/{lora.Id}", new { lora = LoraDto.From(lora, UploadDir(brain.Value, accountId)), taskId = task.Id });
        });

        group.MapPost("/", async (HttpRequest request, BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, CancellationToken ct) =>
        {
            var form = await ReadFormAsync(request, ct);
            if (form.Files.GetFile("file") is not { Length: > 0 } file || !file.FileName.EndsWith(Extension, StringComparison.OrdinalIgnoreCase))
            {
                throw new MediaException(400, $"The 'file' part must be a {Extension} file.");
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
                var lora = await AddAsync(db, accountId, name, form["baseModel"], path, file.Length, sha, card, ct, file.FileName);
                return Results.Created($"/api/loras/{lora.Id}", LoraDto.From(lora, dir));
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
                return Results.Problem(statusCode: 404, title: "Not found");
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

        return api;
    }

    /// <summary>Where the LoRA files an account uploaded live.</summary>
    public static string UploadDir(BrainOptions brain, Guid accountId) => Path.Combine(brain.DataDir, "media", "loras", accountId.ToString("N"));

    /// <summary>
    /// Checks the card and fills what is known: <c>step</c> is the training step, read from the end of the file name
    /// (<c>zq7vex-h3-1000.safetensors</c> gives "1000") when the caller gave none. <c>recommendedWeight</c> and <c>note</c> only
    /// come from the caller. Other keys are kept as they are.
    /// </summary>
    public static string NormalizeCard(JsonElement? card, string fileName)
    {
        if (card is { ValueKind: not JsonValueKind.Object })
        {
            throw new MediaException(400, "'card' must be a JSON object.");
        }

        var node = (card is { } c ? JsonNode.Parse(c.GetRawText()) as JsonObject : null) ?? new JsonObject();
        switch (node["step"]?.GetValueKind())
        {
            case null or JsonValueKind.Null:
                node.Remove("step");
                if (StepOf(fileName) is { } step)
                {
                    node["step"] = step;
                }

                break;
            case JsonValueKind.Number:
                node["step"] = node["step"]!.ToJsonString();
                break;
            case JsonValueKind.String:
                break;
            default:
                throw new MediaException(400, "'card.step' must be a string or an integer.");
        }

        switch (node["recommendedWeight"]?.GetValueKind())
        {
            case null or JsonValueKind.Null:
                node.Remove("recommendedWeight");
                break;
            case JsonValueKind.Number:
                break;
            case JsonValueKind.String when double.TryParse(node["recommendedWeight"]!.GetValue<string>(), CultureInfo.InvariantCulture, out var weight):
                node["recommendedWeight"] = weight;
                break;
            default:
                throw new MediaException(400, "'card.recommendedWeight' must be a number.");
        }

        if (node["note"]?.GetValueKind() is { } kind && kind is not (JsonValueKind.String or JsonValueKind.Null))
        {
            throw new MediaException(400, "'card.note' must be a string.");
        }

        return node.ToJsonString();
    }

    private static string? StepOf(string fileName) =>
        TrailingNumber().Match(Path.GetFileNameWithoutExtension(fileName)) is { Success: true } m && m.Groups[1].Value.TrimStart('0') is { Length: > 0 } step ? step : null;

    [GeneratedRegex(@"(?:^|[-_.])(?:step[-_]?)?(\d{3,9})$", RegexOptions.IgnoreCase)]
    private static partial Regex TrailingNumber();

    private static async Task<Lora> AddAsync(BrainDbContext db, Guid accountId, string? name, string? baseModel, string path, long bytes, string sha, JsonElement? card, CancellationToken ct, string? originalFileName = null)
    {
        var clean = string.IsNullOrWhiteSpace(name) ? Path.GetFileNameWithoutExtension(path) : name.Trim();
        if (await db.Set<Lora>().AnyAsync(l => l.Name == clean, ct))
        {
            throw new MediaException(409, $"A LoRA named '{clean}' already exists.");
        }

        var lora = new Lora
        {
            AccountId = accountId,
            Name = clean,
            BaseModel = baseModel?.Trim() ?? "",
            Path = path,
            Bytes = bytes,
            Sha256 = sha,
            CardJson = NormalizeCard(card, originalFileName ?? path),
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
            throw new MediaException(400, "'card' is not valid JSON.");
        }
    }

    /// <summary>Reads an upload; Kestrel caps request bodies at 30 MB, so the limit is raised first (the feature is read-only under TestServer).</summary>
    private static async Task<IFormCollection> ReadFormAsync(HttpRequest request, CancellationToken ct)
    {
        if (request.HttpContext.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } feature)
        {
            feature.MaxRequestBodySize = IMediaStore.MaxUploadBytes;
        }

        if (!request.HasFormContentType)
        {
            throw new MediaException(400, "Send the request as multipart/form-data.");
        }

        try
        {
            return await request.ReadFormAsync(ct);
        }
        catch (InvalidDataException ex)
        {
            throw new MediaException(400, $"The multipart body is malformed: {ex.Message}");
        }
    }
}
