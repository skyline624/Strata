using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Modules.Image;

internal sealed record Candidate(Guid Id, string Caption);
internal sealed record PrepareBody(Guid[] Sources, Guid[]? References);
internal sealed record CaptionBody(Guid Id, string? Identity);
internal sealed record TrainBody(string Identity, Candidate[] Candidates, int Steps = 16, string Model = "qwen-image-2.1");

internal sealed class CreativeJobs(IMediaStore media, ITaskService tasks, IScheduler scheduler, IEngineCatalog catalog,
    IServiceScopeFactory scopes, IOptions<BrainOptions> options)
{
    private static string Scripts => Path.Combine(AppContext.BaseDirectory, "creative");

    // Moteurs fictifs qui ne servent qu'à réserver des cartes (engine.py est vide) : une carte, ou les deux (modules/image/creative-dual).
    private const string OneGpu = "image-creative";
    private const string TwoGpus = "image-creative-dual";

    internal static void Map(RouteGroupBuilder image)
    {
        image.MapPost("/scenes/{id:guid}/render", (Guid id, ICurrentAccount current, CreativeJobs jobs, CancellationToken ct) =>
            jobs.Render(current.AccountId!.Value, id, ct));
        image.MapPost("/characters/prepare", (PrepareBody body, ICurrentAccount current, CreativeJobs jobs, CancellationToken ct) =>
            jobs.Prepare(current.AccountId!.Value, body, ct));
        image.MapPost("/characters/train", (TrainBody body, ICurrentAccount current, CreativeJobs jobs, CancellationToken ct) =>
            jobs.Train(current.AccountId!.Value, body, ct));
        image.MapPost("/characters/caption", (CaptionBody body, ICurrentAccount current, ILlmClient llm, CreativeJobs jobs, CancellationToken ct) =>
            jobs.Caption(current.AccountId!.Value, body, llm, ct));
    }

    private const string CaptionSystem = """
        You write captions for LoRA training images. Describe only what changes from one picture to the next: the pose, the facial expression, the framing and shot size, the camera angle and the background. Do not describe the character's fixed appearance (face, hair, skin, body, usual outfit): a trigger word stands for it, and you must never write that word or any name. Answer with one short sentence in English, with no quotation marks and nothing else.
        """;

    // Légende d'une image du dataset par un modèle vision du serveur ; l'utilisateur attend, donc synchrone.
    private async Task<IResult> Caption(Guid owner, CaptionBody body, ILlmClient llm, CancellationToken ct)
    {
        var item = await Input(owner, body.Id, MediaKind.Image, ct);
        var identity = body.Identity?.Trim();
        var text = string.IsNullOrEmpty(identity) || identity.Length > 128
            ? "Caption this image."
            : $"Caption this image. Trigger word, never to be written: {identity}";
        LlmReply reply;
        try
        {
            reply = await llm.ChatAsync(owner, null,
                [new LlmMessage("system", CaptionSystem), new LlmMessage("user", text, Images: [new LlmImage(await File.ReadAllBytesAsync(media.PathOf(item), ct), item.MimeType)])],
                [], maxTokens: 200, options: new LlmOptions { Temperature = 0.3f, ReasoningOff = true }, ct: ct);
        }
        catch (LlmUnavailableException ex) { throw new ImageException(409, ex.Message); }
        var caption = reply.Text.Trim().Trim('"', '\'', '«', '»', '“', '”').Trim();
        if (caption.Length == 0) throw new ImageException(502, "Le modèle n’a rien répondu.");
        return Results.Ok(new { caption = caption.Length > 4000 ? caption[..4000] : caption });
    }

    private async Task<MediaAsset> Input(Guid owner, Guid id, MediaKind kind, CancellationToken ct)
    {
        var item = await media.FindAsync(owner, id, ct);
        return item?.Kind == kind ? item : throw new ImageException(404, "Média introuvable.");
    }

    private async Task<IResult> Render(Guid owner, Guid id, CancellationToken ct)
    {
        var mesh = await Input(owner, id, MediaKind.Model, ct);
        var task = await tasks.CreateAsync(owner, ImageModels.Module, "scene-render", TaskPriority.Batch, ct);
        tasks.Run(task.Id, async (progress, token) =>
        {
            var target = media.NewScratchPath(".png");
            try
            {
                await progress.ReportAsync(0, 1, "Rendu Blender");
                var start = new ProcessStartInfo("/opt/blender/blender") { UseShellExecute = false };
                foreach (var arg in new[] { "--background", "--factory-startup", "--disable-autoexec", "-t", "4",
                    "--python-exit-code", "1", "--python", Path.Combine(Scripts, "render.py"), "--", media.PathOf(mesh), target })
                    start.ArgumentList.Add(arg);
                await Execute(start, token);
                var image = await media.ImportFileAsync(owner, target, "rendu-scene.png", token);
                return JsonSerializer.Serialize(new { renderId = image.Id, sceneId = id });
            }
            finally { File.Delete(target); }
        });
        return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
    }

    private async Task<IResult> Prepare(Guid owner, PrepareBody body, CancellationToken ct)
    {
        if (body.Sources is not { Length: > 0 and <= 12 } || body.References?.Length > 8)
            throw new ImageException(400, "Choisissez entre 1 et 12 sources et au plus 8 références.");
        var sources = new List<object>();
        foreach (var id in body.Sources.Distinct())
        {
            var source = await media.FindAsync(owner, id, ct);
            if (source?.Kind is not (MediaKind.Image or MediaKind.Video)) throw new ImageException(404, "Source introuvable.");
            sources.Add(new { id = id.ToString("N"), type = source.Kind == MediaKind.Image ? "image" : "video", chemin = media.PathOf(source) });
        }
        var refs = new List<string>();
        foreach (var id in body.References ?? []) refs.Add(media.PathOf(await Input(owner, id, MediaKind.Image, ct)));
        var task = await tasks.CreateAsync(owner, ImageModels.Module, "character-candidates", TaskPriority.Batch, ct);
        tasks.Run(task.Id, async (progress, token) =>
        {
            var work = media.NewScratchPath(".candidates");
            Directory.CreateDirectory(work);
            try
            {
                await progress.ReportAsync(0, 1, "Détection des visages");
                var request = new
                {
                    sources,
                    references = refs,
                    modeles_visages = "/import/studio-modules/visages",
                    options = new { candidats_max = 100, octets_max = 256 * 1024 * 1024 },
                    selection_max = 32
                };
                await File.WriteAllTextAsync(Path.Combine(work, "request.json"), JsonSerializer.Serialize(request), token);
                var start = new ProcessStartInfo("/opt/trellis2/runtime/environnements/trellis2/bin/python") { UseShellExecute = false };
                start.ArgumentList.Add(Path.Combine(Scripts, "prepare.py"));
                start.ArgumentList.Add(work);
                await Execute(start, token);
                using var data = JsonDocument.Parse(await File.ReadAllTextAsync(Path.Combine(work, "candidats.json"), token));
                var candidates = new List<object>();
                foreach (var entry in data.RootElement.GetProperty("candidats").EnumerateArray())
                {
                    var file = entry.GetProperty("apercu").GetString()!;
                    var item = await media.ImportFileAsync(owner, file, Path.GetFileName(file), token);
                    candidates.Add(new
                    {
                        id = item.Id,
                        bytes = item.Bytes,
                        caption = "",
                        selected = entry.GetProperty("selectionne").GetBoolean(),
                        group = entry.GetProperty("groupe").GetInt32(),
                        source = entry.GetProperty("source_id").GetString()
                    });
                }
                return JsonSerializer.Serialize(new { candidates });
            }
            finally { Directory.Delete(work, recursive: true); }
        });
        return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
    }

    private async Task<IResult> Train(Guid owner, TrainBody body, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(body.Identity) || body.Identity.Length > 128 || body.Candidates is not { Length: > 0 and <= 128 }
            || body.Steps is < 1 or > 2000 || body.Candidates.Any(c => c is null || string.IsNullOrWhiteSpace(c.Caption) || c.Caption.Length > 4000))
            throw new ImageException(400, "Vérifiez le nom, les légendes et le nombre de pas.");
        var dataset = new List<object>();
        foreach (var c in body.Candidates)
        {
            var item = await Input(owner, c.Id, MediaKind.Image, ct);
            dataset.Add(new { image = media.PathOf(item), prompt = body.Identity.Trim() + ", " + c.Caption.Trim() });
        }
        var engineId = body.Model switch
        {
            "qwen-image-2.1" => "image-qwen",
            "minimax-h3" => "video-h3",
            "ltx-2.5" => "video-ltx",
            _ => throw new ImageException(400, "Modèle d’entraînement inconnu.")
        };
        var engine = catalog.Find(engineId) ?? throw new ImageException(503, "Moteur d’entraînement indisponible.");
        // L'entraînement H3 tient sur les deux cartes (torchrun) ; LTX et Qwen restent sur une seule, le minimum du manifeste
        // étant ce que l'ordonnanceur réserve (le maximum ne sert qu'à partir de 0).
        return await Start(owner, "lora-training", engineId == "video-h3" ? TwoGpus : OneGpu, async (work, start, token) =>
        {
            await File.WriteAllTextAsync(Path.Combine(work, "dataset.json"), JsonSerializer.Serialize(dataset), token);
            start.FileName = Path.Combine(engine.EngineDir, ".venv", "bin", "python");
            start.Environment["PYTHONPATH"] = engine.EngineDir;
            start.Environment["DIFFSYNTH_SKIP_DOWNLOAD"] = "True";
            foreach (var arg in new[] { Path.Combine(Scripts, engineId == "image-qwen" ? "train.py" : "train_video.py"), work, Path.Combine(options.Value.ModelsDir!, body.Model),
                body.Steps.ToString(CultureInfo.InvariantCulture) }) start.ArgumentList.Add(arg);
            await Execute(start, token);
            var checkpoint = Path.Combine(work, "checkpoint.safetensors");
            var dir = Path.Combine(options.Value.DataDir, "media", "loras", owner.ToString("N"));
            Directory.CreateDirectory(dir);
            var lora = new Lora
            {
                AccountId = owner,
                Name = body.Identity.Trim(),
                BaseModel = body.Model,
                Bytes = new FileInfo(checkpoint).Length,
                CreatedAt = DateTimeOffset.UtcNow
            };
            await using (var stream = File.OpenRead(checkpoint))
                lora.Sha256 = Convert.ToHexStringLower(await SHA256.HashDataAsync(stream, token));
            lora.Path = Path.Combine(dir, lora.Id.ToString("N") + ".safetensors");
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            File.Move(checkpoint, lora.Path);
            try
            {
                db.Add(lora);
                try { await db.SaveChangesAsync(CancellationToken.None); }
                catch (DbUpdateException ex) when (ex.InnerException is Microsoft.Data.Sqlite.SqliteException { SqliteExtendedErrorCode: 2067 })
                {
                    // Le même personnage peut être entraîné plusieurs fois, y compris avec un autre modèle.
                    lora.Name = $"{lora.Name} ({body.Model}, {lora.Id:N})";
                    await db.SaveChangesAsync(CancellationToken.None);
                }
            }
            catch { File.Delete(lora.Path); throw; }
            return JsonSerializer.Serialize(new { loraId = lora.Id, name = lora.Name });
        }, ct);
    }

    private async Task<IResult> Start(Guid owner, string kind, string reservation, Func<string, ProcessStartInfo, CancellationToken, Task<string>> execute, CancellationToken ct)
    {
        var task = await tasks.CreateAsync(owner, ImageModels.Module, kind, TaskPriority.Batch, ct);
        tasks.Run(task.Id, async (progress, token) =>
        {
            await progress.ReportAsync(0, 1, "En attente du GPU");
            await using var lease = await scheduler.AcquireAsync(new WorkRequest(task.Id, ImageModels.Module, reservation, null, WorkPriority.Batch, owner), token);
            var work = media.NewScratchPath(".creative");
            Directory.CreateDirectory(work);
            try
            {
                var start = new ProcessStartInfo { UseShellExecute = false, WorkingDirectory = work };
                start.Environment["CUDA_VISIBLE_DEVICES"] = string.Join(',', lease.Gpus.Select(g => g.ToString(CultureInfo.InvariantCulture)));
                start.Environment["HF_HUB_OFFLINE"] = "1";
                start.Environment["TRANSFORMERS_OFFLINE"] = "1";
                await progress.ReportAsync(0, 1, kind);
                return await execute(work, start, token);
            }
            finally { Directory.Delete(work, recursive: true); }
        });
        return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
    }

    private static async Task Execute(ProcessStartInfo start, CancellationToken token)
    {
        using var child = Process.Start(start) ?? throw new IOException("Moteur indisponible.");
        try { await child.WaitForExitAsync(token); }
        finally
        {
            if (!child.HasExited) child.Kill(entireProcessTree: true);
            await child.WaitForExitAsync(CancellationToken.None);
        }
        if (child.ExitCode != 0) throw new IOException($"Échec du moteur ({child.ExitCode}).");
    }
}
