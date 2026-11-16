using System.Text;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Llm;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>A summary request that passed validation: the transcription exists, is finished, and the language is settled.</summary>
public sealed record SummaryPlan(Guid TranscriptionId, Guid AccountId, string Style, string? Model, string Language);

/// <summary>Summaries of transcriptions, shared by the HTTP endpoint (as a task) and the MCP <c>summarize</c> tool (inline).</summary>
public sealed class SummaryService(BrainDbContext db, ILlmClient llm, TimeProvider time)
{
    /// <summary>Checks a request against the current account's data. Fails with an <see cref="AudioException"/>.</summary>
    public async Task<SummaryPlan> PlanAsync(Guid accountId, Guid transcriptionId, string style, string? model, string? language, CancellationToken ct)
    {
        if (!SummaryPrompts.Styles.Contains(style))
        {
            throw new AudioException(400, $"Unknown style. Use one of: {string.Join(", ", SummaryPrompts.Styles)}.");
        }

        if (language is not null && !SummaryPrompts.Languages.Contains(language))
        {
            throw new AudioException(400, $"Unknown language. Use one of: {string.Join(", ", SummaryPrompts.Languages)}.");
        }

        var t = await db.Set<Transcription>().FirstOrDefaultAsync(x => x.Id == transcriptionId, ct)
            ?? throw new AudioException(404, "Transcription not found.");
        if (t.Status != TranscriptionStatus.Succeeded)
        {
            throw new AudioException(409, "The transcription is not finished.");
        }

        return new SummaryPlan(t.Id, accountId, style, model, language ?? (t.Language?.StartsWith("fr", StringComparison.OrdinalIgnoreCase) == true ? "fr" : "en"));
    }

    /// <summary>Generates and stores the summary. Works without a current account (background task): the plan carries it.</summary>
    public async Task<SummaryRecord> RunAsync(SummaryPlan plan, CancellationToken ct)
    {
        var source = await db.Set<Transcription>().IgnoreQueryFilters().FirstAsync(x => x.Id == plan.TranscriptionId && x.AccountId == plan.AccountId, ct);
        var names = await Views.PersonNamesAsync(db.Set<Person>().IgnoreQueryFilters().Where(p => p.AccountId == plan.AccountId), [source], ct);
        var unknown = plan.Language == "fr" ? "INCONNU" : "UNKNOWN";
        var prompt = SummaryPrompts.Build(Formats.ToPromptDialogue(Views.DisplayTurns(source, names), unknown), plan.Style, plan.Language);

        var text = new StringBuilder();
        await foreach (var delta in llm.CompleteAsync(plan.AccountId, plan.Model, [("user", prompt)], ct: ct))
        {
            text.Append(delta);
        }

        var record = new SummaryRecord
        {
            AccountId = plan.AccountId,
            TranscriptionId = plan.TranscriptionId,
            Style = plan.Style,
            Model = plan.Model,
            Language = plan.Language,
            Text = text.ToString().Trim(),
            CreatedAt = time.GetUtcNow(),
        };
        db.Add(record);
        await db.SaveChangesAsync(ct);
        return record;
    }
}
