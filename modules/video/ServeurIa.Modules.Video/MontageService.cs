using System.Globalization;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

/// <summary>A clip ready for ffmpeg: file, what ffprobe found, and how it comes in after the previous one.</summary>
public sealed record MontageClip(string Path, double Duration, bool HasAudio, double Fps, string Transition, double TransitionSeconds);

/// <summary>Montages: clips cut or cross-faded together, optional music, H.264 + AAC. CPU only, so no engine lease: just a task running ffmpeg.</summary>
public sealed class MontageService(IServiceScopeFactory scopes, ITaskService tasks, IMediaStore media, Ffmpeg ffmpeg, TimeProvider time)
{
    public const int MaxItems = 100;
    public const double DefaultFadeSeconds = 1;

    private const int SampleRate = 48000;

    public static readonly IReadOnlyDictionary<string, (int Width, int Height)> Profiles = new Dictionary<string, (int, int)>
    {
        ["720p"] = (1280, 720),
        ["1080p"] = (1920, 1080),
    };

    public async Task<Montage> StartAsync(Guid accountId, MontageBody body, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();

        if (body.Items is not { Count: > 0 })
        {
            throw new VideoException(400, "A montage needs at least one clip.");
        }

        if (body.Items.Count > MaxItems)
        {
            throw new VideoException(400, $"At most {MaxItems} clips per montage.");
        }

        var profile = body.Profile ?? "720p";
        if (!Profiles.ContainsKey(profile))
        {
            throw new VideoException(400, "Unknown profile. Use 720p or 1080p.");
        }

        var items = new List<MontageItem>();
        foreach (var item in body.Items)
        {
            if ((item.SequenceId is null) == (item.MediaId is null))
            {
                throw new VideoException(400, "Each clip needs exactly one of 'sequenceId' or 'mediaId'.");
            }

            var mediaId = item.MediaId;
            if (item.SequenceId is { } sequenceId)
            {
                var sequence = await db.Set<Sequence>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == sequenceId, ct)
                    ?? throw new VideoException(404, $"Sequence {sequenceId} not found.");
                mediaId = sequence.MediaId is not null && sequence.State == JobState.Succeeded
                    ? sequence.MediaId
                    : throw new VideoException(409, $"Sequence {sequenceId} has not produced a video.");
            }

            var clip = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == mediaId, ct)
                ?? throw new VideoException(404, $"Media {mediaId} not found.");
            if (clip.Kind != MediaKind.Video)
            {
                throw new VideoException(400, $"Media {mediaId} is {clip.Kind.ToString().ToLowerInvariant()}, a clip must be a video.");
            }

            var transition = (item.Transition ?? "cut").ToLowerInvariant();
            if (transition is not ("cut" or "fade"))
            {
                throw new VideoException(400, "A transition is 'cut' or 'fade'.");
            }

            var seconds = item.TransitionSeconds ?? DefaultFadeSeconds;
            if (!(transition == "cut" && seconds == 0) && (!double.IsFinite(seconds) || seconds is < 0.05 or > 10))
            {
                throw new VideoException(400, "'transitionSeconds' must be between 0.05 and 10, or zero for a cut.");
            }

            items.Add(new MontageItem(clip.Id, item.SequenceId, transition, seconds));
        }

        if (body.MusicMediaId is { } musicId)
        {
            var music = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == musicId, ct)
                ?? throw new VideoException(404, $"Media {musicId} not found.");
            if (music.Kind == MediaKind.Image)
            {
                throw new VideoException(400, "The music must be an audio file.");
            }
        }

        var task = await tasks.CreateAsync(accountId, VideoModels.Module, "montage", TaskPriority.Batch, ct);
        var montage = new Montage
        {
            AccountId = accountId,
            Name = string.IsNullOrWhiteSpace(body.Name) ? $"Montage {time.GetUtcNow():yyyy-MM-dd HH:mm}" : body.Name.Trim(),
            ItemsJson = JsonSerializer.Serialize(items, Views.Json),
            MusicMediaId = body.MusicMediaId,
            Profile = profile,
            State = JobState.Queued,
            TaskId = task.Id,
            CreatedAt = time.GetUtcNow(),
        };
        db.Add(montage);
        await db.SaveChangesAsync(ct);

        tasks.Run(task.Id, (progress, token) => RunAsync(montage, items, progress, token));
        return montage;
    }

    /// <summary>The ffmpeg arguments of a montage. Every clip is brought to the same size, rate and audio format, then chained.</summary>
    public static IReadOnlyList<string> BuildArgs(IReadOnlyList<MontageClip> clips, string? musicPath, string profile, string outputPath)
    {
        var (width, height) = Profiles[profile];
        var fps = Math.Clamp((int)Math.Round(clips[0].Fps), 1, 60);
        var graph = new List<string>();
        var inputs = new List<string>();
        for (var i = 0; i < clips.Count; i++)
        {
            inputs.AddRange(["-i", clips[i].Path]);
            graph.Add($"[{i}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p,setpts=PTS-STARTPTS[v{i}]");
            var source = clips[i].HasAudio ? $"[{i}:a]" : $"anullsrc=r={SampleRate}:cl=stereo,";
            // The audio is cut or padded to the picture, so the fades line up.
            graph.Add($"{source}aresample={SampleRate},aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=duration={F(clips[i].Duration)},asetpts=PTS-STARTPTS[a{i}]");
        }

        string video = "v0", audio = "a0";
        var length = clips[0].Duration;
        for (var i = 1; i < clips.Count; i++)
        {
            var next = clips[i];
            var fade = next.Transition == "fade" ? Math.Min(next.TransitionSeconds, Math.Min(length, next.Duration) / 2) : 0;
            if (fade >= 0.04)
            {
                graph.Add($"[{video}][v{i}]xfade=transition=fade:duration={F(fade)}:offset={F(length - fade)}[vx{i}]");
                graph.Add($"[{audio}][a{i}]acrossfade=d={F(fade)}[ax{i}]");
                length += next.Duration - fade;
            }
            else
            {
                graph.Add($"[{video}][{audio}][v{i}][a{i}]concat=n=2:v=1:a=1[vx{i}][ax{i}]");
                length += next.Duration;
            }

            // concat and xfade leave a timebase that the next xfade refuses to mix with a clip's: bring it back to the frame rate.
            graph.Add($"[vx{i}]fps={fps},settb=1/{fps}[vy{i}]");
            (video, audio) = ($"vy{i}", $"ax{i}");
        }

        graph.Add($"[{video}]null[vout]");
        if (musicPath is not null)
        {
            inputs.AddRange(["-i", musicPath]);
            var m = clips.Count;
            graph.Add($"[{m}:a]aresample={SampleRate},aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=duration={F(length)},afade=t=out:st={F(Math.Max(0, length - 1.5))}:d=1.5[music]");
            graph.Add($"[{audio}][music]amix=inputs=2:duration=first:dropout_transition=0:weights='1 0.6'[aout]");
        }
        else
        {
            graph.Add($"[{audio}]anull[aout]");
        }

        return
        [
            .. inputs,
            "-filter_complex", string.Join(';', graph),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            outputPath,
        ];
    }

    /// <summary>Length of the finished montage.</summary>
    public static double TotalSeconds(IReadOnlyList<MontageClip> clips)
    {
        var length = clips[0].Duration;
        for (var i = 1; i < clips.Count; i++)
        {
            var fade = clips[i].Transition == "fade" ? Math.Min(clips[i].TransitionSeconds, Math.Min(length, clips[i].Duration) / 2) : 0;
            length += clips[i].Duration - (fade >= 0.04 ? fade : 0);
        }

        return length;
    }

    private async Task<string?> RunAsync(Montage montage, List<MontageItem> items, ITaskProgress progress, CancellationToken ct)
    {
        var output = media.NewScratchPath(".mp4");
        try
        {
            await Update(montage.Id, m => m.State = JobState.Running);
            await progress.ReportAsync(0, 100, "cut");
            var clips = new List<MontageClip>();
            foreach (var item in items)
            {
                var row = await Load(montage.AccountId, item.MediaId, ct);
                var path = media.PathOf(row);
                var probe = await ffmpeg.ProbeAsync(path, ct) ?? throw new InvalidOperationException("ffprobe is not installed.");
                clips.Add(new MontageClip(path, probe.DurationSeconds ?? row.DurationSeconds ?? throw new InvalidOperationException($"Unknown duration of {row.Id}."), probe.HasAudio, probe.Fps ?? 24, item.Transition, item.TransitionSeconds));
            }

            string? music = montage.MusicMediaId is { } musicId ? media.PathOf(await Load(montage.AccountId, musicId, ct)) : null;
            var total = TotalSeconds(clips);
            await ffmpeg.RunAsync(
                BuildArgs(clips, music, montage.Profile, output),
                ct,
                async (key, value) =>
                {
                    if (key is "out_time_us" or "out_time_ms" && long.TryParse(value, CultureInfo.InvariantCulture, out var micros) && micros > 0)
                    {
                        await progress.ReportAsync(Math.Min(98, (long)(micros / 1e6 / total * 100)), 100, "encode");
                    }
                });

            var stored = await media.ImportFileAsync(montage.AccountId, output, $"montage-{montage.Id.ToString("N")[..8]}.mp4", ct);
            var json = JsonSerializer.Serialize(new { montageId = montage.Id, mediaId = stored.Id }, Views.Json);
            await progress.ReportAsync(100, 100, "done");
            await tasks.CompleteAsync(montage.TaskId, json, CancellationToken.None);
            await Update(montage.Id, m =>
            {
                m.State = JobState.Succeeded;
                m.MediaId = stored.Id;
            });
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            File.Delete(output);
            await Update(montage.Id, m => m.State = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            File.Delete(output);
            await tasks.FailAsync(montage.TaskId, ex.Message, CancellationToken.None);
            await Update(montage.Id, m =>
            {
                m.State = JobState.Failed;
                m.Error = ex.Message;
            });
            throw;
        }
    }

    private async Task<MediaAsset> Load(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var row = await db.Set<MediaAsset>().OwnedBy(accountId).FirstOrDefaultAsync(m => m.Id == id, ct)
            ?? throw new InvalidOperationException($"Media {id} is gone.");
        return File.Exists(media.PathOf(row)) ? row : throw new InvalidOperationException($"The file of media {id} is gone.");
    }

    private async Task Update(Guid id, Action<Montage> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Montage>().IgnoreQueryFilters().FirstOrDefaultAsync(m => m.Id == id) is { } montage)
        {
            change(montage);
            await db.SaveChangesAsync();
        }
    }

    private static string F(double seconds) => seconds.ToString("0.###", CultureInfo.InvariantCulture);
}
