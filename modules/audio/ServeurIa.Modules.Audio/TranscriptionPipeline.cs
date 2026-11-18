using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public sealed record TranscriptionRequest(string? Language, bool Diarize = true, uint? NumSpeakers = null, uint? MinSpeakers = null, uint? MaxSpeakers = null, bool SplitChannels = false);

/// <summary>
/// File to transcription: Transcribe and Diarize in one lease, word-to-speaker alignment, turns, person recognition.
/// Runs as a task, so progress and cancellation come from the task service.
/// </summary>
public sealed class TranscriptionPipeline(
    IServiceScopeFactory scopes,
    ITaskService tasks,
    AudioEngineClient engine,
    IOptions<BrainOptions> brain,
    IOptions<AudioOptions> options,
    TimeProvider time)
{
    private readonly AudioOptions _options = options.Value;

    /// <summary>Where uploads of an account live.</summary>
    public string MediaDir(Guid accountId) => Path.Combine(brain.Value.DataDir, "media", accountId.ToString());

    /// <summary>Copies an upload into the account's media folder; returns the path.</summary>
    public async Task<string> SaveAsync(Guid accountId, Stream content, string? fileName, CancellationToken ct)
    {
        var dir = MediaDir(accountId);
        Directory.CreateDirectory(dir);
        var extension = Path.GetExtension(fileName ?? "");
        if (extension.Length is 0 or > 8 || !extension.Skip(1).All(char.IsAsciiLetterOrDigit))
        {
            extension = ".bin";
        }

        var path = Path.Combine(dir, Guid.NewGuid().ToString("N") + extension);
        await using var file = File.Create(path);
        await content.CopyToAsync(file, ct);
        return path;
    }

    /// <summary>
    /// A server-side file an API caller may transcribe: it must lie under the account's own media folder or one of
    /// <see cref="AudioOptions.MediaDirs"/>. Anything else (including <c>..</c> tricks) is refused.
    /// </summary>
    public string ResolveMediaPath(Guid accountId, string path)
    {
        // shortcut: lexical check only, a symlink inside an allowed folder can point outside; upgrade by resolving link targets.
        var full = Path.GetFullPath(path);
        var allowed = new[] { MediaDir(accountId) }.Concat(_options.MediaDirs)
            .Select(d => Path.GetFullPath(d).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + Path.DirectorySeparatorChar);
        if (!allowed.Any(root => full.StartsWith(root, OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)))
        {
            throw new AudioException(403, "This path is not under an allowed media folder.");
        }

        return File.Exists(full) ? full : throw new AudioException(404, "File not found.");
    }

    /// <summary>
    /// Transcribes and waits: returns once the transcription is stored (or has failed), with the id and the ended task.
    /// Leaving early (<paramref name="ct"/>) cancels the work, so a caller that gave up does not keep an engine busy.
    /// </summary>
    public async Task<(Guid TranscriptionId, TaskInfo Task)> TranscribeAsync(Guid accountId, string mediaPath, string title, TranscriptionRequest request, CancellationToken ct)
    {
        var finished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var (id, taskId) = await StartAsync(accountId, mediaPath, title, request, finished, ct);
        try
        {
            TaskInfo? ended = null;
            await foreach (var info in tasks.WatchAsync(taskId, ct))
            {
                ended = info;
            }

            ended ??= await tasks.GetAsync(taskId, ct) ?? throw new AudioException(404, "Task not found.");
            // The task ends before the transcription is stored; a task cancelled while queued never runs, so there is nothing to wait for.
            if (ended.State != TaskState.Cancelled)
            {
                await finished.Task.WaitAsync(ct);
            }

            return (id, ended);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            await tasks.CancelAsync(taskId, CancellationToken.None);
            throw;
        }
    }

    /// <summary>Interactive for short audio, batch for long. Length is estimated before decoding (WAV header, else a typical compressed bitrate).</summary>
    public WorkPriority PriorityFor(string path)
    {
        var length = new FileInfo(path).Length;
        // shortcut: size-based estimate, 16 kB/s is a 128 kbit/s codec; upgrade by asking the engine for the duration.
        var seconds = Wav.Duration(path) ?? length / 16_000.0;
        return seconds < _options.InteractiveMaxSeconds ? WorkPriority.Interactive : WorkPriority.Batch;
    }

    public Task<(Guid TranscriptionId, Guid TaskId)> StartAsync(Guid accountId, string mediaPath, string title, TranscriptionRequest request, CancellationToken ct) =>
        StartAsync(accountId, mediaPath, title, request, null, ct);

    /// <param name="finished">Completed once the work has written its last state (success, failure or cancellation).</param>
    private async Task<(Guid TranscriptionId, Guid TaskId)> StartAsync(Guid accountId, string mediaPath, string title, TranscriptionRequest request, TaskCompletionSource? finished, CancellationToken ct)
    {
        var priority = PriorityFor(mediaPath);
        var task = await tasks.CreateAsync(accountId, "audio", "transcription", priority == WorkPriority.Interactive ? TaskPriority.Interactive : TaskPriority.Batch, ct);
        var transcription = new Transcription
        {
            AccountId = accountId,
            Title = title,
            MediaPath = mediaPath,
            TaskId = task.Id,
            Status = TranscriptionStatus.Queued,
            CreatedAt = time.GetUtcNow(),
        };
        await using (var scope = scopes.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            db.Add(transcription);
            await db.SaveChangesAsync(ct);
        }

        tasks.Run(task.Id, async (progress, token) =>
        {
            try
            {
                await Update(transcription.Id, t => t.Status = TranscriptionStatus.Running);
                await ExecuteAsync(transcription.Id, task.Id, accountId, mediaPath, priority, request, progress, token);
                return JsonSerializer.Serialize(new { transcriptionId = transcription.Id }, Stored.Json);
            }
            catch (OperationCanceledException)
            {
                await Update(transcription.Id, t => t.Status = TranscriptionStatus.Cancelled);
                throw;
            }
            catch (Exception ex)
            {
                // The task ends first: whoever sees the transcription failed must never find its task still running.
                await tasks.FailAsync(task.Id, ex.Message, CancellationToken.None);
                await Update(transcription.Id, t =>
                {
                    t.Status = TranscriptionStatus.Failed;
                    t.Error = ex.Message;
                });
                throw;
            }
            finally
            {
                finished?.TrySetResult();
            }
        });
        return (transcription.Id, task.Id);
    }

    private async Task ExecuteAsync(Guid id, Guid taskId, Guid accountId, string path, WorkPriority priority, TranscriptionRequest request, ITaskProgress progress, CancellationToken ct)
    {
        var analysis = await engine.AnalyzeAsync(
            accountId,
            priority,
            path,
            request.Language,
            request.Diarize,
            request.NumSpeakers,
            (fraction, stage) => progress.ReportAsync((long)(fraction * 100), 100, stage),
            ct,
            request.MinSpeakers,
            request.MaxSpeakers, request.SplitChannels);

        await progress.ReportAsync(95, 100, "align");
        var (turns, speakers) = Build(analysis, _options);

        await progress.ReportAsync(97, 100, "recognize");
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        // Background code has no current account: the filter would hide everything, so ask for the account explicitly.
        var prints = await db.Set<VoicePrint>().IgnoreQueryFilters().Where(p => p.AccountId == accountId).ToListAsync(ct);
        var known = prints.GroupBy(p => p.PersonId)
            .Select(g => new KnownPerson(g.Key, [.. g.Select(p => new KnownPrint(p.ModelId, p.Vector))]))
            .ToList();
        var matches = Recognition.Recognize(
            speakers.Where(s => s.Vector is not null && s.ModelId is not null).Select(s => new SpeakerVoice(s.Label, s.ModelId!, s.Vector!, s.SpeechSeconds)),
            known,
            _options).ToDictionary(m => m.Label);
        speakers = [.. speakers.Select(s => matches.TryGetValue(s.Label, out var m) ? s with { PersonId = m.PersonId, Score = m.Score } : s)];

        var transcription = await db.Set<Transcription>().IgnoreQueryFilters().FirstAsync(t => t.Id == id, ct);
        Stored.Set(transcription, turns, speakers);
        transcription.Language = new[] { analysis.Transcript.Language, request.Language }.FirstOrDefault(l => !string.IsNullOrEmpty(l))
            ?? LanguageDetector.Detect(analysis.Transcript.Text);
        transcription.DurationSeconds = analysis.Transcript.DurationSeconds;
        await progress.ReportAsync(100, 100, "done");
        // The task ends first (see the failure path): a finished transcription always has a finished task.
        await tasks.CompleteAsync(taskId, JsonSerializer.Serialize(new { transcriptionId = id }, Stored.Json), CancellationToken.None);
        transcription.Status = TranscriptionStatus.Succeeded;
        await db.SaveChangesAsync(ct);
    }

    /// <summary>Alignment and turn grouping, and the speakers found in the turns (with their embeddings when diarization gave them).</summary>
    public static (List<Turn> Turns, List<StoredSpeaker> Speakers) Build(EngineAnalysis analysis, AudioOptions options)
    {
        var words = analysis.Transcript.Words.Select(w => new TimedWord(w.Text, w.Start, w.End, w.Confidence)).ToList();
        if (words.Count == 0)
        {
            // An engine without word timing: each segment stands for one long word.
            words = [.. analysis.Transcript.Segments.Select(s => new TimedWord(s.Text.Trim(), s.Start, s.End))];
        }

        var segments = (analysis.Diarization?.Turns ?? []).Select(t => new SpeakerSegment(t.Speaker, t.Start, t.End)).ToList();
        var turns = analysis.Transcript.ChannelsAligned
            ? analysis.Transcript.Segments.Select(s => new Turn(s.Speaker.Length > 0 ? s.Speaker : null, s.Start, s.End, s.Text,
                s.Words.Select(w => new TimedWord(w.Text, w.Start, w.End, w.Confidence)).ToList())).ToList()
            : Alignment.GroupIntoTurns(words, segments, options.TurnGapSeconds);
        var embeddings = (analysis.Diarization?.Speakers ?? []).ToDictionary(s => s.Speaker);
        var speakers = turns.Where(t => t.Speaker is not null).Select(t => t.Speaker!).Distinct().Order(StringComparer.Ordinal)
            .Select(label => embeddings.TryGetValue(label, out var e)
                ? new StoredSpeaker(label, null, null, e.SpeechSeconds, e.ModelId, [.. e.Vector])
                : new StoredSpeaker(label, null, null, turns.Where(t => t.Speaker == label).Sum(t => t.End - t.Start), null, null))
            .ToList();
        return (turns, speakers);
    }

    private async Task Update(Guid id, Action<Transcription> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var transcription = await db.Set<Transcription>().IgnoreQueryFilters().FirstOrDefaultAsync(t => t.Id == id);
        if (transcription is not null)
        {
            change(transcription);
            await db.SaveChangesAsync();
        }
    }
}
