using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.AspNetCore.StaticFiles;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

public sealed record AssignSpeakerBody(Guid? PersonId, string? Name, bool AddPrint, bool Consent);

public sealed record SummaryBody(Guid TranscriptionId, string Style, string? Model, string? Language);

public static class TranscriptionEndpoints
{
    public const long MaxUploadBytes = 1L << 30;

    public static void MapTranscriptionEndpoints(this RouteGroupBuilder audio)
    {
        var group = audio.MapGroup("/transcriptions");

        group.MapPost("/", Upload);

        group.MapGet("/", async (BrainDbContext db, CancellationToken ct) =>
            (await db.Set<Transcription>().OrderByDescending(t => t.CreatedAt).ToListAsync(ct)).Select(Views.ToSummary));

        group.MapGet("/{id:guid}", async (Guid id, BrainDbContext db, IOptions<AudioOptions> options, CancellationToken ct) =>
            await Load(db, id, ct) is { } t
                ? Results.Ok(Views.ToDto(t, await Views.PersonNamesAsync(db.Set<Person>(), [t], ct), options.Value))
                : NotFound());

        group.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, ITaskService tasks, CancellationToken ct) =>
        {
            if (await Load(db, id, ct) is not { } t)
            {
                return NotFound();
            }

            await tasks.CancelAsync(t.TaskId, ct);
            db.Remove(t);
            await db.SaveChangesAsync(ct);
            TryDelete(t.MediaPath);
            return Results.NoContent();
        });

        group.MapGet("/{id:guid}/media", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await Load(db, id, ct) is { } t && File.Exists(t.MediaPath)
                ? Results.File(t.MediaPath, ContentType(t.MediaPath), enableRangeProcessing: true)
                : NotFound());

        group.MapGet("/{id:guid}/export", async (Guid id, string? format, bool? words, HttpContext http, BrainDbContext db, CancellationToken ct) =>
        {
            if (await Load(db, id, ct) is not { } t)
            {
                return NotFound();
            }

            if (t.Status != TranscriptionStatus.Succeeded)
            {
                throw new AudioException(409, "The transcription is not finished.");
            }

            var (body, contentType, extension) = Export(t, await Views.PersonNamesAsync(db.Set<Person>(), [t], ct), (format ?? "json").ToLowerInvariant(), words == true);
            var name = Path.GetFileNameWithoutExtension(t.Title) is { Length: > 0 } stem ? stem : "transcription";
            http.Response.Headers.ContentDisposition = $"attachment; filename*=UTF-8''{Uri.EscapeDataString(name + extension)}";
            return Results.Text(body, contentType, Encoding.UTF8);
        });

        group.MapPut("/{id:guid}/speakers/{label}", AssignSpeaker);

        group.MapGet("/{id:guid}/summaries", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            (await db.Set<SummaryRecord>().Where(s => s.TranscriptionId == id).OrderByDescending(s => s.CreatedAt).ToListAsync(ct)).Select(Views.ToDto));

        var summaries = audio.MapGroup("/summaries");
        summaries.MapPost("/", StartSummary);
        summaries.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
        {
            var removed = await db.Set<SummaryRecord>().Where(s => s.Id == id).ExecuteDeleteAsync(ct);
            return removed > 0 ? Results.NoContent() : NotFound();
        });
    }

    private static async Task<IResult> Upload(HttpRequest request, ICurrentAccount current, TranscriptionPipeline pipeline, CancellationToken ct)
    {
        AudioErrors.AllowBody(request, MaxUploadBytes);
        if (!request.HasFormContentType)
        {
            throw new AudioException(400, "Send the audio as multipart/form-data with a 'file' part.");
        }

        var form = await request.ReadFormAsync(ct);
        if (form.Files.GetFile("file") is not { Length: > 0 } file)
        {
            throw new AudioException(400, "The 'file' part is missing or empty.");
        }

        var accountId = current.AccountId!.Value;
        string path;
        await using (var content = file.OpenReadStream())
        {
            path = await pipeline.SaveAsync(accountId, content, file.FileName, ct);
        }

        var language = form["language"].ToString();
        uint? speakers = uint.TryParse(form["numSpeakers"], out var n) && n > 0 ? n : null;
        var (id, taskId) = await pipeline.StartAsync(
            accountId,
            path,
            Path.GetFileName(file.FileName) is { Length: > 0 } name ? name : "recording",
            new TranscriptionRequest(language.Length > 0 ? language : null, !string.Equals(form["diarize"], "false", StringComparison.OrdinalIgnoreCase), speakers),
            ct);
        return Results.Accepted($"/api/audio/transcriptions/{id}", new { transcriptionId = id, taskId });
    }

    private static async Task<IResult> AssignSpeaker(
        Guid id,
        string label,
        AssignSpeakerBody body,
        BrainDbContext db,
        PersonRegistry registry,
        ICurrentAccount current,
        IOptions<AudioOptions> options,
        CancellationToken ct)
    {
        if (await Load(db, id, ct) is not { } t)
        {
            return NotFound();
        }

        var speakers = Stored.Speakers(t);
        var speaker = speakers.FirstOrDefault(s => s.Label == label);
        if (speaker is null)
        {
            return NotFound();
        }

        if (body.AddPrint)
        {
            if (!body.Consent)
            {
                throw new AudioException(400, "Consent is required to keep a voice print.");
            }

            if (speaker.Vector is not { Length: > 0 } || speaker.ModelId is null)
            {
                throw new AudioException(400, "This speaker has no voice print to keep.");
            }
        }

        Person? person = null;
        if (body.PersonId is { } personId)
        {
            person = await registry.GetAsync(personId, ct);
        }
        else if (!string.IsNullOrWhiteSpace(body.Name))
        {
            person = await registry.FindOrCreateAsync(current.AccountId!.Value, body.Name, ct);
        }
        else if (body.AddPrint)
        {
            throw new AudioException(400, "Choose a person or give a name to keep the voice print.");
        }

        // A person is one voice: free the name from any other speaker of this recording.
        Stored.SetSpeakers(t, [.. speakers.Select(s =>
            s.Label == label ? s with { PersonId = person?.Id, Score = null }
            : person is not null && s.PersonId == person.Id ? s with { PersonId = null, Score = null } : s)]);
        await db.SaveChangesAsync(ct);

        if (body.AddPrint && person is not null)
        {
            await registry.AddPrintAsync(person, speaker.Vector!, speaker.ModelId!, speaker.SpeechSeconds, $"transcription:{id}:{label}", body.Consent, ct);
        }

        return Results.Ok(Views.ToDto(t, await Views.PersonNamesAsync(db.Set<Person>(), [t], ct), options.Value));
    }

    private static async Task<IResult> StartSummary(
        SummaryBody body,
        BrainDbContext db,
        ICurrentAccount current,
        ITaskService tasks,
        IServiceScopeFactory scopes,
        CancellationToken ct)
    {
        if (!SummaryPrompts.Styles.Contains(body.Style))
        {
            throw new AudioException(400, $"Unknown style. Use one of: {string.Join(", ", SummaryPrompts.Styles)}.");
        }

        if (body.Language is not null && !SummaryPrompts.Languages.Contains(body.Language))
        {
            throw new AudioException(400, $"Unknown language. Use one of: {string.Join(", ", SummaryPrompts.Languages)}.");
        }

        if (await Load(db, body.TranscriptionId, ct) is not { } t)
        {
            return NotFound();
        }

        if (t.Status != TranscriptionStatus.Succeeded)
        {
            throw new AudioException(409, "The transcription is not finished.");
        }

        var accountId = current.AccountId!.Value;
        var language = body.Language ?? (t.Language?.StartsWith("fr", StringComparison.OrdinalIgnoreCase) == true ? "fr" : "en");
        var task = await tasks.CreateAsync(accountId, "audio", "summary", TaskPriority.Interactive, ct);
        var transcriptionId = t.Id;
        tasks.Run(task.Id, async (progress, token) =>
        {
            await progress.ReportAsync(0, 1, "summarize");
            await using var scope = scopes.CreateAsyncScope();
            var work = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            // No current account in a background task: query explicitly and ignore the filter.
            var source = await work.Set<Transcription>().IgnoreQueryFilters().FirstAsync(x => x.Id == transcriptionId && x.AccountId == accountId, token);
            var names = await Views.PersonNamesAsync(work.Set<Person>().IgnoreQueryFilters().Where(p => p.AccountId == accountId), [source], token);
            var unknown = language == "fr" ? "INCONNU" : "UNKNOWN";
            var prompt = SummaryPrompts.Build(Formats.ToPromptDialogue(Views.DisplayTurns(source, names), unknown), body.Style, language);

            var text = new StringBuilder();
            await foreach (var delta in scope.ServiceProvider.GetRequiredService<ILlmClient>().CompleteAsync(accountId, body.Model, [("user", prompt)], token))
            {
                text.Append(delta);
            }

            var record = new SummaryRecord
            {
                AccountId = accountId,
                TranscriptionId = transcriptionId,
                Style = body.Style,
                Model = body.Model,
                Language = language,
                Text = text.ToString().Trim(),
                CreatedAt = DateTimeOffset.UtcNow,
            };
            work.Add(record);
            await work.SaveChangesAsync(token);
            return JsonSerializer.Serialize(new { summaryId = record.Id }, Stored.Json);
        });
        return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
    }

    private static (string Body, string ContentType, string Extension) Export(Transcription t, IReadOnlyDictionary<Guid, string> names, string format, bool words)
    {
        var turns = Views.DisplayTurns(t, names);
        return format switch
        {
            "text" => (Formats.ToPlainText(turns), "text/plain", ".txt"),
            "srt" => (Formats.ToSrt(turns), "application/x-subrip", ".srt"),
            "vtt" => (Formats.ToVtt(turns), "text/vtt", ".vtt"),
            "dialogue" => (Formats.ToDialogue(turns), "text/plain", ".dialogue.txt"),
            "json" => (JsonSerializer.Serialize(ToJson(t, names, turns, words), Stored.Json), "application/json", ".json"),
            _ => throw new AudioException(400, $"Unknown format. Use one of: {string.Join(", ", Formats.Names)}."),
        };
    }

    private static object ToJson(Transcription t, IReadOnlyDictionary<Guid, string> names, List<Turn> display, bool words)
    {
        var raw = Stored.Turns(t);
        return new
        {
            id = t.Id,
            title = t.Title,
            language = t.Language,
            durationSeconds = t.DurationSeconds,
            speakers = Stored.Speakers(t).Select(s => new
            {
                label = s.Label,
                personId = s.PersonId,
                name = s.PersonId is { } id && names.TryGetValue(id, out var n) ? n : null,
                score = s.Score,
                speechSeconds = s.SpeechSeconds,
            }),
            turns = display.Select((d, i) => new
            {
                speaker = d.Speaker,
                speakerLabel = raw[i].Speaker,
                start = d.Start,
                end = d.End,
                text = d.Text,
                words = words ? d.Words : null,
            }),
        };
    }

    private static Task<Transcription?> Load(BrainDbContext db, Guid id, CancellationToken ct) =>
        db.Set<Transcription>().FirstOrDefaultAsync(t => t.Id == id, ct);

    private static IResult NotFound() => Results.Problem(statusCode: 404, title: "Not found");

    public static string ContentType(string path) =>
        new FileExtensionContentTypeProvider().TryGetContentType(path, out var type) ? type : "application/octet-stream";

    public static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
            // Best effort: the row is gone, a leftover file is harmless.
        }
    }
}
