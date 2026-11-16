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

public sealed record TranscriptionRequest(string? Language, bool Diarize = true, uint? NumSpeakers = null);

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

    /// <summary>Interactive for short audio, batch for long. Length is estimated before decoding (WAV header, else a typical compressed bitrate).</summary>
    public WorkPriority PriorityFor(string path)
    {
        var length = new FileInfo(path).Length;
        // shortcut: size-based estimate, 16 kB/s is a 128 kbit/s codec; upgrade by asking the engine for the duration.
        var seconds = Wav.Duration(path) ?? length / 16_000.0;
        return seconds < _options.InteractiveMaxSeconds ? WorkPriority.Interactive : WorkPriority.Batch;
    }

    public async Task<(Guid TranscriptionId, Guid TaskId)> StartAsync(Guid accountId, string mediaPath, string title, TranscriptionRequest request, CancellationToken ct)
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
            await Update(transcription.Id, t => t.Status = TranscriptionStatus.Running);
            try
            {
                await ExecuteAsync(transcription.Id, accountId, mediaPath, priority, request, progress, token);
            }
            catch (OperationCanceledException)
            {
                await Update(transcription.Id, t => t.Status = TranscriptionStatus.Cancelled);
                throw;
            }
            catch (Exception ex)
            {
                await Update(transcription.Id, t =>
                {
                    t.Status = TranscriptionStatus.Failed;
                    t.Error = ex.Message;
                });
                throw;
            }

            return JsonSerializer.Serialize(new { transcriptionId = transcription.Id }, Stored.Json);
        });
        return (transcription.Id, task.Id);
    }

    private async Task ExecuteAsync(Guid id, Guid accountId, string path, WorkPriority priority, TranscriptionRequest request, ITaskProgress progress, CancellationToken ct)
    {
        var analysis = await engine.AnalyzeAsync(
            accountId,
            priority,
            path,
            request.Language,
            request.Diarize,
            request.NumSpeakers,
            (fraction, stage) => progress.ReportAsync((long)(fraction * 100), 100, stage),
            ct);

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
        transcription.Status = TranscriptionStatus.Succeeded;
        await db.SaveChangesAsync(ct);
        await progress.ReportAsync(100, 100, "done");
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
        var turns = Alignment.GroupIntoTurns(words, segments, options.TurnGapSeconds);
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
