using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>
/// The YouTube video: the assembled audio under the background, 1080p at 30 fps. The loop of the background is encoded once
/// (H.264 crf 18, no B-frames), then repeated with <c>-c:v copy</c> while only the audio is encoded (AAC 320 kb/s): an hour of music
/// costs the encoding of a few seconds of picture. CPU only. Stages: <c>loop</c> (0-10), <c>encode</c> (10-98), <c>import</c> (99), <c>done</c> (100).
/// </summary>
public sealed class VideoService(IServiceScopeFactory scopes, ITaskService tasks, IMediaStore media, Ffmpeg ffmpeg, PlaylistJobs jobs)
{
    /// <summary>A video of more than four hours would keep the CPU busy too long.</summary>
    public const double MaxAudioSeconds = 4 * 3600;

    /// <summary>A background clip that loops with a fade or back and forth is held in memory while the loop is made.</summary>
    public const double MaxClipSeconds = 30;

    private const double Tolerance = 0.05;

    public async Task<Playlist> StartAsync(Guid accountId, Guid playlistId, VideoBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var playlist = await PlaylistService.FindAsync(db, accountId, playlistId, ct);
        if (Views.Running(playlist.VideoState))
        {
            throw new MusicException(409, "A video of this playlist is already being made.");
        }

        if (Views.Running(playlist.AssemblyState))
        {
            throw new MusicException(409, "Wait for the assembly to end: the video uses its audio.");
        }

        var mode = PlaylistService.LoopMode(body.LoopMode) ?? playlist.LoopMode;
        var fade = PlaylistService.LoopFade(body.LoopFadeSeconds) ?? playlist.LoopFadeSeconds;
        var audio = playlist.AssemblyMediaId is { } audioId ? await media.FindAsync(accountId, audioId, ct) : null;
        var background = playlist.BackgroundMediaId is { } backgroundId ? await media.FindAsync(accountId, backgroundId, ct) : null;
        if (audio is null)
        {
            throw new MusicException(409, "Assemble the playlist first: the video needs its audio.");
        }

        if (background is null)
        {
            throw new MusicException(409, "Choose a background (an image or a video) first.");
        }

        if (!File.Exists(media.PathOf(audio)) || !File.Exists(media.PathOf(background)))
        {
            throw new MusicException(409, "The audio or the background is gone from the library.");
        }

        if (audio.DurationSeconds > MaxAudioSeconds)
        {
            throw new MusicException(400, $"The video of a playlist lasts at most {MaxAudioSeconds / 3600:0} hours.");
        }

        if (background.Kind == MediaKind.Video)
        {
            var clip = background.DurationSeconds ?? throw new MusicException(409, "The duration of the background clip is unknown.");
            if (mode != PlaylistFfmpeg.Plain && clip > MaxClipSeconds)
            {
                throw new MusicException(400, $"A background that loops with a fade or back and forth lasts at most {MaxClipSeconds:0} seconds. Use the plain loop for a longer clip.");
            }

            if (mode == PlaylistFfmpeg.Xfade && fade > clip / 2 + Tolerance)
            {
                throw new MusicException(400, "The fade of the loop is longer than half of the background clip.");
            }
        }

        var task = await tasks.CreateAsync(accountId, MusicModule.ModuleId, "video", TaskPriority.Batch, ct);
        var started = await jobs.UpdateAsync(playlistId, p =>
        {
            p.LoopMode = mode;
            p.LoopFadeSeconds = fade;
            p.VideoState = JobState.Queued;
            p.VideoTaskId = task.Id;
            p.VideoError = null;
        });

        var title = Prompts.VideoTitleOf(playlist);
        tasks.Run(task.Id, (progress, token) => RunAsync(accountId, playlistId, task.Id, title, audio, background, mode, fade, progress, token));
        return started ?? playlist;
    }

    private async Task<string?> RunAsync(
        Guid accountId, Guid playlistId, Guid taskId, string title, MediaAsset audio, MediaAsset background, string mode, double fade, ITaskProgress progress, CancellationToken ct)
    {
        var loop = media.NewScratchPath(".mp4");
        var output = media.NewScratchPath(".mp4");
        try
        {
            await jobs.UpdateAsync(playlistId, p => p.VideoState = JobState.Running);
            await progress.ReportAsync(0, 100, "loop");
            var image = background.Kind == MediaKind.Image;
            var (frames, fadeFrames) = image ? (0, 0) : PlaylistFfmpeg.LoopFrames(background.DurationSeconds ?? 0, mode, fade);
            await ffmpeg.RunAsync(PlaylistFfmpeg.LoopArgs(media.PathOf(background), loop, image, mode, frames, fadeFrames), ct);

            var seconds = audio.DurationSeconds ?? (await ffmpeg.ProbeAsync(media.PathOf(audio), ct))?.DurationSeconds ?? throw new InvalidOperationException("Unknown duration of the audio.");
            await progress.ReportAsync(10, 100, "encode");
            await ffmpeg.RunAsync(
                PlaylistFfmpeg.VideoArgs(loop, media.PathOf(audio), output, seconds),
                ct,
                async (key, value) =>
                {
                    if (key is "out_time_us" or "out_time_ms" && long.TryParse(value, CultureInfo.InvariantCulture, out var micros) && micros > 0)
                    {
                        await progress.ReportAsync(10 + Math.Min(88, (long)(micros / 1e6 / seconds * 88)), 100, "encode");
                    }
                });

            await progress.ReportAsync(99, 100, "import");
            var stored = await media.ImportFileAsync(accountId, output, PlaylistJobs.FileName(title, "mp4"), ct);
            var json = JsonSerializer.Serialize(new { playlistId, mediaId = stored.Id, durationSeconds = stored.DurationSeconds ?? seconds }, Views.Json);
            await progress.ReportAsync(100, 100, "done");
            await tasks.CompleteAsync(taskId, json, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p =>
            {
                p.VideoState = JobState.Succeeded;
                p.VideoMediaId = stored.Id;
            });
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await jobs.UpdateAsync(playlistId, p => p.VideoState = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            await tasks.FailAsync(taskId, ex.Message, CancellationToken.None);
            await jobs.UpdateAsync(playlistId, p =>
            {
                p.VideoState = JobState.Failed;
                p.VideoError = ex.Message;
            });
            throw;
        }
        finally
        {
            File.Delete(loop);
            File.Delete(output);
        }
    }
}

/// <summary>The thumbnail of the playlist video, made at once (a fraction of a second, no task) with <see cref="ThumbnailRenderer"/>.</summary>
public sealed class ThumbnailService(IServiceScopeFactory scopes, IMediaStore media, Ffmpeg ffmpeg, PlaylistJobs jobs)
{
    public async Task<Playlist> CreateAsync(Guid accountId, Guid playlistId, ThumbnailBody body, CancellationToken ct)
    {
        Playlist playlist;
        MediaAsset? source;
        await using (var scope = scopes.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            playlist = await PlaylistService.FindAsync(db, accountId, playlistId, ct);
        }

        var sourceId = body.ImageMediaId ?? playlist.BackgroundMediaId ?? throw new MusicException(409, "Choose a background, or give 'imageMediaId'.");
        source = await media.FindAsync(accountId, sourceId, ct) ?? throw new MusicException(404, $"Media {sourceId} not found.");
        if (source.Kind == MediaKind.Audio || !File.Exists(media.PathOf(source)))
        {
            throw new MusicException(source.Kind == MediaKind.Audio ? 400 : 409, source.Kind == MediaKind.Audio ? "The thumbnail needs an image or a video." : "The image is gone from the library.");
        }

        // Without texts of its own, the thumbnail says the video title cut at its "|": the name before it, the rest as subtitle.
        var (title, subtitle) = SplitTitle(Prompts.VideoTitleOf(playlist));
        var useStored = playlist.ThumbnailTitle.Length > 0;
        var spec = ThumbnailRenderer.Validate(
            body.Title ?? (useStored ? playlist.ThumbnailTitle : title),
            body.Subtitle ?? (useStored ? playlist.ThumbnailSubtitle : subtitle),
            body.Color ?? playlist.ThumbnailColor,
            body.Position ?? playlist.ThumbnailPosition);

        var frame = source.Kind == MediaKind.Video ? media.NewScratchPath(".png") : null;
        var jpeg = media.NewScratchPath(".jpg");
        try
        {
            if (frame is not null)
            {
                await ffmpeg.RunAsync(["-i", media.PathOf(source), "-frames:v", "1", frame], ct);
            }

            var bytes = await Task.Run(() => ThumbnailRenderer.Render(frame ?? media.PathOf(source), spec), ct);
            await File.WriteAllBytesAsync(jpeg, bytes, ct);
            var stored = await media.ImportFileAsync(accountId, jpeg, PlaylistJobs.FileName($"{playlist.Name} thumbnail", "jpg"), ct);
            return await jobs.UpdateAsync(playlistId, p =>
            {
                p.ThumbnailTitle = spec.Title;
                p.ThumbnailSubtitle = spec.Subtitle ?? "";
                p.ThumbnailColor = spec.Color;
                p.ThumbnailPosition = spec.Position;
                p.ThumbnailMediaId = stored.Id;
            }) ?? playlist;
        }
        finally
        {
            File.Delete(jpeg);
            if (frame is not null)
            {
                File.Delete(frame);
            }
        }
    }

    /// <summary>"NEON HIGHWAY '86 | 2 Hour Synthwave Mix" gives ("NEON HIGHWAY '86", "2 Hour Synthwave Mix"); without a pipe there is no subtitle.</summary>
    public static (string Title, string Subtitle) SplitTitle(string title) =>
        title.IndexOf('|', StringComparison.Ordinal) is var i and >= 0 ? (title[..i].Trim(), title[(i + 1)..].Trim()) : (title.Trim(), "");
}
