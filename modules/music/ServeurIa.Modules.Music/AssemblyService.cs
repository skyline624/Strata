using System.Globalization;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>Writes the state of the jobs of a playlist (the background tasks have no request, hence no current account).</summary>
public sealed class PlaylistJobs(IServiceScopeFactory scopes, TimeProvider time)
{
    public async Task<Playlist?> UpdateAsync(Guid playlistId, Action<Playlist> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Playlist>().IgnoreQueryFilters().FirstOrDefaultAsync(p => p.Id == playlistId) is { } playlist)
        {
            change(playlist);
            playlist.UpdatedAt = time.GetUtcNow();
            await db.SaveChangesAsync();
            return playlist;
        }

        return null;
    }

    /// <summary>A file name for a media: the title without the characters a file system refuses.</summary>
    public static string FileName(string title, string extension)
    {
        var clean = Chapters.OneLine(new string([.. title.Select(c => char.IsControl(c) || "\\/:*?\"<>|".Contains(c, StringComparison.Ordinal) ? ' ' : c)])).Trim('.', ' ');
        clean = clean.Length > 100 ? clean[..100].Trim('.', ' ') : clean;
        return $"{(clean.Length > 0 ? clean : "playlist")}.{extension}";
    }
}

/// <summary>A retained take on its way to the assembly.</summary>
public sealed record AssemblyTrack(Guid TrackId, string Title, Guid MediaId);

/// <summary>
/// The playlist audio: the retained takes in order, normalised to 48 kHz stereo, joined with a qsin cross-fade, as mp3 320 kb/s or
/// 16-bit wav, with the chapters. CPU only (ffmpeg), so no engine lease: just a Batch task. Stages of the task:
/// <c>normalize n/N</c> (0-35), <c>assemble</c> (35-97), <c>import</c> (98), <c>done</c> (100).
/// </summary>
public sealed class AssemblyService(IServiceScopeFactory scopes, ITaskService tasks, IMediaStore media, Ffmpeg ffmpeg, PlaylistJobs jobs)
{
    public async Task<Playlist> StartAsync(Guid accountId, Guid playlistId, AssembleBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var playlist = await PlaylistService.FindAsync(db, accountId, playlistId, ct);
        if (Views.Running(playlist.AssemblyState))
        {
            throw new MusicException(409, "An assembly of this playlist is already running.");
        }

        var format = PlaylistService.Format(body.Format) ?? playlist.AssemblyFormat;
        var fade = PlaylistService.Fade(body.FadeSeconds) ?? playlist.FadeSeconds;
        var all = await PlaylistService.TracksAsync(db, accountId, playlistId, ct);
        var retained = all.Where(t => t.RetainedTakeMediaId is { } r && t.Takes.Contains(r)).ToList();
        if (retained.Count == 0)
        {
            throw new MusicException(409, "No track has a retained take. Retain one take per track first.");
        }

        if (retained.Count > Chapters.MaxTracks)
        {
            throw new MusicException(400, $"At most {Chapters.MaxTracks} tracks per assembly ({retained.Count} have a retained take).");
        }

        var ids = retained.Select(t => t.RetainedTakeMediaId!.Value).ToList();
        var rows = await db.Set<MediaAsset>().OwnedBy(accountId).Where(m => ids.Contains(m.Id)).ToDictionaryAsync(m => m.Id, ct);
        var list = new List<AssemblyTrack>();
        foreach (var track in retained)
        {
            var id = track.RetainedTakeMediaId!.Value;
            if (!rows.TryGetValue(id, out var row) || !File.Exists(media.PathOf(row)))
            {
                throw new MusicException(409, $"The retained take of track {track.Position + 1} is gone from the library.");
            }

            if (Chapters.OneLine(track.Title).Length == 0)
            {
                throw new MusicException(400, $"Track {track.Position + 1} has no title.");
            }

            list.Add(new AssemblyTrack(track.Id, Chapters.OneLine(track.Title), id));
        }

        Chapters.VerifyFade([.. list.Select(t => rows[t.MediaId].DurationSeconds).OfType<double>()], fade);
        var omitted = all.Where(t => retained.All(r => r.Id != t.Id)).Select(t => t.Id).ToList();

        var task = await tasks.CreateAsync(accountId, MusicModule.ModuleId, "assembly", TaskPriority.Batch, ct);
        var started = await jobs.UpdateAsync(playlistId, p =>
        {
            p.AssemblyFormat = format;
            p.FadeSeconds = fade;
            p.AssemblyState = JobState.Queued;
            p.AssemblyTaskId = task.Id;
            p.AssemblyError = null;
        });

        var name = playlist.Name;
        tasks.Run(task.Id, (progress, token) => RunAsync(accountId, playlistId, task.Id, name, list, omitted, format, fade, progress, token));
        return started ?? playlist;
    }

    private async Task<string?> RunAsync(
        Guid accountId, Guid playlistId, Guid taskId, string name, List<AssemblyTrack> list, IReadOnlyList<Guid> omitted, string format, double fade, ITaskProgress progress, CancellationToken ct)
    {
        var scratch = new List<string>();
        var output = media.NewScratchPath("." + format);
        try
        {
            await jobs.UpdateAsync(playlistId, p => p.AssemblyState = JobState.Running);
            var normalized = new List<string>();
            for (var i = 0; i < list.Count; i++)
            {
                await progress.ReportAsync(35L * i / list.Count, 100, $"normalize {i + 1}/{list.Count}");
                var row = await media.FindAsync(accountId, list[i].MediaId, ct) ?? throw new InvalidOperationException($"Media {list[i].MediaId} is gone.");
                var source = media.PathOf(row);
                if (!File.Exists(source))
                {
                    throw new InvalidOperationException($"The file of media {row.Id} is gone.");
                }

                var target = media.NewScratchPath(".flac");
                scratch.Add(target);
                await ffmpeg.RunAsync(PlaylistFfmpeg.NormalizeArgs(source, target), ct);
                normalized.Add(target);
            }

            // The lengths come from the normalised files: they set the chapters, to the sample.
            var durations = new List<double>();
            foreach (var file in normalized)
            {
                var probe = await ffmpeg.ProbeAsync(file, ct) ?? throw new InvalidOperationException("ffprobe is not installed.");
                durations.Add(probe.DurationSeconds ?? throw new InvalidOperationException("Unknown duration of a track."));
            }

            Chapters.VerifyFade(durations, fade);
            var total = Chapters.TotalSeconds(durations, fade);
            await progress.ReportAsync(35, 100, "assemble");
            await ffmpeg.RunAsync(
                PlaylistFfmpeg.AssembleArgs(normalized, output, fade, format, name),
                ct,
                async (key, value) =>
                {
                    if (key is "out_time_us" or "out_time_ms" && long.TryParse(value, CultureInfo.InvariantCulture, out var micros) && micros > 0)
                    {
                        await progress.ReportAsync(35 + Math.Min(62, (long)(micros / 1e6 / total * 62)), 100, "assemble");
                    }
                });

            await progress.ReportAsync(98, 100, "import");
            var stored = await media.ImportFileAsync(accountId, output, PlaylistJobs.FileName(name, format), ct);
            var starts = Chapters.Starts(durations, fade);
            var chapters = list.Select((t, i) => new Chapter(t.TrackId, starts[i], t.Title)).ToList();
            var text = Chapters.Text(chapters);
            var json = JsonSerializer.Serialize(
                new
                {
                    playlistId,
                    mediaId = stored.Id,
                    durationSeconds = stored.DurationSeconds ?? total,
                    chaptersText = text,
                    chapters = chapters.Select(c => new { c.TrackId, startSeconds = Math.Round(c.StartSeconds, 3), timestamp = Chapters.Timestamp(c.StartSeconds), c.Title }),
                    omittedTrackIds = omitted,
                },
                Views.Json);
            await progress.ReportAsync(100, 100, "done");
            await tasks.CompleteAsync(taskId, json, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p =>
            {
                p.AssemblyState = JobState.Succeeded;
                p.AssemblyMediaId = stored.Id;
                p.ChaptersText = text;
            });
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await jobs.UpdateAsync(playlistId, p => p.AssemblyState = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            await tasks.FailAsync(taskId, ex.Message, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p =>
            {
                p.AssemblyState = JobState.Failed;
                p.AssemblyError = ex.Message;
            });
            throw;
        }
        finally
        {
            foreach (var file in scratch.Append(output))
            {
                File.Delete(file);
            }
        }
    }
}
