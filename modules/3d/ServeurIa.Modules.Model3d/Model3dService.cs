using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Grpc.Core;
using Microsoft.Extensions.Options;
using ServeurIa.Contracts.Model3d.V1;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Media;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Engines;
using Model3dGrpc = ServeurIa.Contracts.Model3d.V1.Model3d;

namespace ServeurIa.Modules.Model3d;

/// <summary>
/// Image to 3D model (or mesh texturing) with TRELLIS.2 or Pixal3D: one GPU lease and one GLB imported into the media library.
/// TRELLIS.2 runs as a process in the environment of the "image-creative" engine; Pixal3D is the resident engine "model3d-pixal3d",
/// called over gRPC like the other modules do. Used by <c>/api/3d</c> and by the MCP tool.
/// </summary>
public sealed class Model3dService(IMediaStore media, ITaskService tasks, IScheduler scheduler, IProfileService profiles, IEngineCatalog catalog, IOptions<BrainOptions> options)
{
    public const string Module = "3d";

    private static string Scripts => Path.Combine(AppContext.BaseDirectory, "3d");

    /// <summary>Whether the engine of the console's name ("trellis2", "pixal3d") is installed on this server.</summary>
    public bool IsAvailable(string engine) => catalog.Find(engine == Model3dRules.Pixal3d ? Model3dRules.Pixal3dEngineId : Model3dRules.TrellisEngineId) is { Installed: true };

    /// <summary>Checks the request and the library files, starts the task and returns its id.</summary>
    public async Task<Guid> StartAsync(Guid owner, Model3dRequest body, CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(Module))
        {
            throw new Model3dException(503, "The 3D module is disabled.");
        }

        var settings = Model3dRules.Validate(body);
        var input = await Input(owner, body.ImageId, MediaKind.Image, ct);
        var mesh = body.MeshId is { } meshId ? await Input(owner, meshId, MediaKind.Model, ct) : null;
        var views = new Dictionary<string, string>();
        foreach (var (name, id) in settings.Views)
        {
            views[name] = media.PathOf(await Input(owner, id, MediaKind.Image, ct));
        }

        if (settings.Engine == Model3dRules.Pixal3d && !IsAvailable(settings.Engine))
        {
            throw new Model3dException(503, "Pixal3D n’est pas installé sur ce serveur.");
        }

        var kind = settings.Texturing ? "texturing" : "mesh";
        var task = await tasks.CreateAsync(owner, Module, kind, TaskPriority.Batch, ct);
        tasks.Run(task.Id, (progress, token) => settings.Engine == Model3dRules.Pixal3d
            ? RunPixal3dAsync(task.Id, owner, settings, input, views, progress, token)
            : RunTrellisAsync(task.Id, owner, settings, input, mesh, views, progress, token));
        return task.Id;
    }

    private async Task<string?> RunTrellisAsync(
        Guid taskId, Guid owner, Model3dSettings settings, MediaAsset input, MediaAsset? mesh, Dictionary<string, string> views, ITaskProgress progress, CancellationToken token)
    {
        await progress.ReportAsync(0, 1, "En attente du GPU");
        await using var lease = await scheduler.AcquireAsync(new WorkRequest(taskId, Module, Model3dRules.TrellisEngineId, null, WorkPriority.Batch, owner), token);
        var work = media.NewScratchPath(".creative");
        Directory.CreateDirectory(work);
        try
        {
            var start = new ProcessStartInfo("/opt/trellis2/runtime/environnements/trellis2/bin/python") { UseShellExecute = false, WorkingDirectory = work };
            start.Environment["CUDA_VISIBLE_DEVICES"] = lease.Gpus.Single().ToString(CultureInfo.InvariantCulture);
            start.Environment["HF_HUB_OFFLINE"] = "1";
            start.Environment["TRANSFORMERS_OFFLINE"] = "1";
            start.Environment["PYTHONPATH"] = "/opt/trellis2/runtime/moteurs/trellis2";
            var cache = Path.Combine(options.Value.DataDir, "cache", "trellis2");
            Directory.CreateDirectory(cache);
            start.Environment["TRITON_CACHE_DIR"] = Path.Combine(cache, "triton");
            start.Environment["XDG_CACHE_HOME"] = cache;

            // Keys of the step file read by trellis2_etape.py; generate.py applies them over its defaults.
            var parameters = Path.Combine(work, "parametres.json");
            await File.WriteAllTextAsync(parameters, JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["resolution"] = settings.Resolution,
                ["graine"] = settings.Seed,
                ["decimation"] = settings.Faces,
                ["taille_texture"] = settings.TextureSize,
                ["retirer_fond"] = settings.RemoveBackground,
                ["symetrique"] = settings.Symmetric,
                ["autres_vues"] = views,
            }), token);
            foreach (var arg in new[] { Path.Combine(Scripts, "generate.py"), media.PathOf(input), work,
                Path.Combine(Scripts, "trellis2.toml"), "/import/studio-modules", "--parametres", parameters })
            {
                start.ArgumentList.Add(arg);
            }

            if (mesh is not null)
            {
                start.ArgumentList.Add("--mesh");
                start.ArgumentList.Add(media.PathOf(mesh));
            }

            await progress.ReportAsync(0, 1, "Démarrage du moteur");
            await Execute(start, work, progress, token);
            var asset = await media.ImportFileAsync(owner, Path.Combine(work, "modele.glb"), "modele.glb", token);
            return JsonSerializer.Serialize(new { mediaId = asset.Id, imageId = input.Id, meshId = mesh?.Id, engine = settings.Engine });
        }
        finally
        {
            Directory.Delete(work, recursive: true);
        }
    }

    private async Task<string?> RunPixal3dAsync(
        Guid taskId, Guid owner, Model3dSettings settings, MediaAsset input, Dictionary<string, string> views, ITaskProgress progress, CancellationToken token)
    {
        var sampling = settings.Sampling!;
        var request = new GenerateRequest
        {
            ImagePath = media.PathOf(input),
            PipelineType = settings.Resolution,
            Seed = (uint)settings.Seed,
            Structure = new StageSettings { Steps = (uint)sampling.StructureSteps, Guidance = (float)sampling.StructureGuidance },
            Shape = new StageSettings { Steps = (uint)sampling.ShapeSteps, Guidance = (float)sampling.ShapeGuidance },
            Texture = new StageSettings { Steps = (uint)sampling.TextureSteps, Guidance = (float)sampling.TextureGuidance },
            TextureSize = (uint)settings.TextureSize,
            Faces = (uint)settings.Faces,
            RemoveBackground = settings.RemoveBackground,
            OutputPath = media.NewScratchPath(".glb"),
        };
        request.Views.Add(views);
        if (settings.Fov is { } fov)
        {
            request.FovDegrees = (float)fov;
        }

        await progress.ReportAsync(0, 1, "En attente du GPU");
        try
        {
            GenerateResult? result = null;
            await using (var lease = await scheduler.AcquireAsync(new WorkRequest(taskId, Module, Model3dRules.Pixal3dEngineId, null, WorkPriority.Batch, owner), token))
            {
                using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
                using var call = new Model3dGrpc.Model3dClient(channel).Generate(request, cancellationToken: token);
                await foreach (var ev in call.ResponseStream.ReadAllAsync(token))
                {
                    switch (ev.EventCase)
                    {
                        case GenerateEvent.EventOneofCase.Progress:
                            await progress.ReportAsync((long)ev.Progress.Done, Math.Max(1, (long)ev.Progress.Total), PixalStage(ev.Progress.Stage));
                            break;
                        case GenerateEvent.EventOneofCase.Result:
                            result = ev.Result;
                            break;
                    }
                }
            }

            if (result is null || !File.Exists(request.OutputPath))
            {
                throw new IOException("Le moteur a terminé sans écrire de modèle.");
            }

            await progress.ReportAsync(1, 1, PixalStage("import"));
            var asset = await media.ImportFileAsync(owner, request.OutputPath, "modele.glb", token);
            return JsonSerializer.Serialize(new { mediaId = asset.Id, imageId = input.Id, meshId = (Guid?)null, engine = settings.Engine });
        }
        catch (RpcException e) when (!token.IsCancellationRequested)
        {
            // The engine's messages are French and fit for the user (out of memory, bad request); anything else is a transport failure.
            throw new IOException(e.Status.Detail is { Length: > 0 } detail ? detail : $"Échec du moteur ({e.StatusCode}).", e);
        }
        finally
        {
            // The engine's file when it was not imported (failure, cancel); an imported file was moved away.
            File.Delete(request.OutputPath);
        }
    }

    private async Task<MediaAsset> Input(Guid owner, Guid id, MediaKind kind, CancellationToken ct)
    {
        var item = await media.FindAsync(owner, id, ct);
        return item?.Kind == kind ? item : throw new Model3dException(404, "Média introuvable.");
    }

    /// <summary>
    /// The French label of a step written in <c>progression.json</c> (<c>{"pas", "total", "etape"}</c>, see <c>Suivi</c> in
    /// trellis2_etape.py); null when the file is empty or not JSON yet.
    /// </summary>
    public static (long Done, long Total, string Stage)? ReadProgress(string? json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json ?? "");
            var root = doc.RootElement;
            var step = root.GetProperty("etape").GetString() ?? "";
            return (root.GetProperty("pas").GetInt64(), Math.Max(1, root.GetProperty("total").GetInt64()), Stages.GetValueOrDefault(step, step));
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException)
        {
            return null;
        }
    }

    /// <summary>The message of <c>erreur.json</c> (<c>{"code", "message", "action", "reessayable"}</c>), which the script writes before a non-zero exit.</summary>
    public static string? ReadFailure(string? json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json ?? "");
            return doc.RootElement.GetProperty("message").GetString() is { Length: > 0 } message ? message : null;
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>The French label of a stage reported by the Pixal3D engine (<c>Progress.stage</c> of model3d.proto).</summary>
    public static string PixalStage(string stage) => PixalStages.GetValueOrDefault(stage, stage);

    private static readonly Dictionary<string, string> PixalStages = new()
    {
        ["swap"] = "Chargement du pipeline sur les cartes",
        ["prepare"] = "Préparation de l’image",
        ["structure"] = "Structure 3D",
        ["shape"] = "Forme (basse résolution)",
        ["upscale"] = "Montée en résolution",
        ["shape_hr"] = "Forme (haute résolution)",
        ["texture"] = "Texture",
        ["decode"] = "Décodage",
        ["export"] = "Export du GLB",
        ["import"] = "Finalisation",
    };

    private static readonly Dictionary<string, string> Stages = new()
    {
        ["chargement"] = "Chargement des modèles",
        ["preparation"] = "Préparation de l’image",
        ["conditionnement"] = "Analyse de l’image",
        ["structure"] = "Structure 3D",
        ["forme"] = "Forme",
        ["encodage"] = "Encodage du maillage",
        ["texture"] = "Texture",
        ["decodage"] = "Décodage",
        ["export"] = "Export du GLB",
        ["fin"] = "Finalisation",
    };

    private static async Task<string?> TryReadAsync(string path)
    {
        try
        {
            return File.Exists(path) ? await File.ReadAllTextAsync(path) : null;
        }
        catch (IOException)
        {
            return null;
        }
    }

    private static async Task Execute(ProcessStartInfo start, string work, ITaskProgress progress, CancellationToken token)
    {
        using var child = Process.Start(start) ?? throw new IOException("Moteur indisponible.");
        try
        {
            var exited = child.WaitForExitAsync(token);
            var last = "";
            while (await Task.WhenAny(exited, Task.Delay(TimeSpan.FromSeconds(1), token)) != exited)
            {
                if (await TryReadAsync(Path.Combine(work, "progression.json")) is { } json && json != last)
                {
                    last = json;
                    if (ReadProgress(json) is var (done, total, stage))
                    {
                        await progress.ReportAsync(done, total, stage);
                    }
                }
            }

            await exited;
        }
        finally
        {
            if (!child.HasExited)
            {
                child.Kill(entireProcessTree: true);
            }

            await child.WaitForExitAsync(CancellationToken.None);
        }

        if (child.ExitCode != 0)
        {
            // The work folder is deleted by the caller: the script's own message has to be read now.
            throw new IOException(ReadFailure(await TryReadAsync(Path.Combine(work, "erreur.json"))) ?? $"Échec du moteur ({child.ExitCode}).");
        }
    }
}
