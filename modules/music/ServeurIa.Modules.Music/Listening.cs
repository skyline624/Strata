using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Music;

internal static class Listening
{
    internal static async Task<IResult> StartAsync(Guid id, bool? lyrics, ICurrentAccount current, IMediaStore media,
        IScheduler scheduler, ITaskService tasks, CancellationToken ct)
    {
        var owner = current.AccountId!.Value;
        var input = await media.FindAsync(owner, id, ct) ?? throw new MusicException(404, "Audio introuvable.");
        if (input.Kind != MediaKind.Audio) throw new MusicException(400, "Choisissez un fichier audio.");
        const string python = "/opt/ecoute/runtime/environnements/ecoute/bin/python";
        if (!File.Exists(python)) throw new MusicException(503, "Le moteur d’écoute est indisponible.");
        var task = await tasks.CreateAsync(owner, MusicModule.ModuleId, "listen", TaskPriority.Batch, ct);
        tasks.Run(task.Id, async (progress, token) =>
        {
            await progress.ReportAsync(0, 2, "En attente du GPU");
            await using var lease = await scheduler.AcquireAsync(new WorkRequest(task.Id, MusicModule.ModuleId,
                "music-listening", null, WorkPriority.Batch, owner), token);
            var dir = media.NewScratchPath(".listen");
            Directory.CreateDirectory(dir);
            try
            {
                var name = Path.GetFileNameWithoutExtension(input.OriginalName) ?? "Audio";
                var engine = Path.Combine(AppContext.BaseDirectory, "listening");
                var start = new ProcessStartInfo(python) { UseShellExecute = false };
                foreach (var arg in new[] { Path.Combine(engine, "analyze.py"), media.PathOf(input), dir,
                    Path.Combine(engine, "ecoute.toml"), "/import/studio-modules", name })
                    start.ArgumentList.Add(arg);
                if (lyrics == true) start.ArgumentList.Add("--lyrics");
                start.Environment["CUDA_VISIBLE_DEVICES"] = lease.Gpus.Single().ToString(CultureInfo.InvariantCulture);
                start.Environment["PYTHONPATH"] = "/opt/ecoute/runtime/moteurs/msst";
                start.Environment["HF_HUB_OFFLINE"] = "1";
                start.Environment["TRANSFORMERS_OFFLINE"] = "1";
                await progress.ReportAsync(1, 2, "Séparation et analyse musicale");
                using var process = Process.Start(start) ?? throw new IOException("Moteur d’écoute indisponible.");
                try { await process.WaitForExitAsync(token); }
                finally
                {
                    if (!process.HasExited) process.Kill(entireProcessTree: true);
                    await process.WaitForExitAsync(CancellationToken.None);
                }
                if (process.ExitCode != 0) throw new IOException("Échec de l’analyse musicale.");
                var result = JsonSerializer.Deserialize<JsonElement>(await File.ReadAllTextAsync(Path.Combine(dir, "result.json"), token));
                var vocals = await media.ImportFileAsync(owner, Path.Combine(dir, "pistes", "voix.flac"), name + " - voix.flac", token);
                var backing = await media.ImportFileAsync(owner, Path.Combine(dir, "pistes", "accompagnement.flac"), name + " - accompagnement.flac", token);
                return JsonSerializer.Serialize(new
                {
                    mediaId = id,
                    vocals = vocals.Id,
                    backing = backing.Id,
                    lyrics = result.GetProperty("lyrics"),
                    fiche = result.GetProperty("fiche"),
                    proposition = result.GetProperty("proposition")
                });
            }
            finally { Directory.Delete(dir, recursive: true); }
        });
        return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
    }
}
