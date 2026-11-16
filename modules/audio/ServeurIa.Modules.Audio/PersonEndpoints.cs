using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;

namespace ServeurIa.Modules.Audio;

public sealed record PersonBody(string Name, string[]? Aliases);

public sealed record MergeBody(Guid IntoId);

public sealed record AddPrintBody(Guid TranscriptionId, string Speaker, bool Consent);

public static class PersonEndpoints
{
    public static void MapPersonEndpoints(this RouteGroupBuilder audio)
    {
        var group = audio.MapGroup("/persons");

        group.MapGet("/", (PersonRegistry registry, CancellationToken ct) => registry.ListAsync(ct));

        group.MapPost("/", async (PersonBody body, PersonRegistry registry, ICurrentAccount current, CancellationToken ct) =>
        {
            var person = await registry.CreateAsync(current.AccountId!.Value, body.Name, body.Aliases, ct);
            return Results.Created($"/api/audio/persons/{person.Id}", await registry.ToDtoAsync(person, ct));
        });

        group.MapPut("/{id:guid}", async (Guid id, PersonBody body, PersonRegistry registry, CancellationToken ct) =>
        {
            var person = await registry.UpdateAsync(await registry.GetAsync(id, ct), body.Name, body.Aliases, ct);
            return Results.Ok(await registry.ToDtoAsync(person, ct));
        });

        group.MapPost("/{id:guid}/merge", async (Guid id, MergeBody body, PersonRegistry registry, CancellationToken ct) =>
        {
            var from = await registry.GetAsync(id, ct);
            var into = await registry.GetAsync(body.IntoId, ct);
            await registry.MergeAsync(from, into, ct);
            return Results.Ok(await registry.ToDtoAsync(into, ct));
        });

        group.MapPost("/{id:guid}/prints", async (Guid id, AddPrintBody body, PersonRegistry registry, BrainDbContext db, CancellationToken ct) =>
        {
            var person = await registry.GetAsync(id, ct);
            if (!body.Consent)
            {
                throw new AudioException(400, "Consent is required to keep a voice print.");
            }

            var transcription = await db.Set<Transcription>().FirstOrDefaultAsync(t => t.Id == body.TranscriptionId, ct)
                ?? throw new AudioException(404, "Transcription not found.");
            var speaker = Stored.Speakers(transcription).FirstOrDefault(s => s.Label == body.Speaker)
                ?? throw new AudioException(404, "Speaker not found in this transcription.");
            if (speaker.Vector is not { Length: > 0 } || speaker.ModelId is null)
            {
                throw new AudioException(400, "This speaker has no voice print to keep.");
            }

            await registry.AddPrintAsync(person, speaker.Vector, speaker.ModelId, speaker.SpeechSeconds, $"transcription:{transcription.Id}:{speaker.Label}", body.Consent, ct);
            return Results.Ok(await registry.ToDtoAsync(person, ct));
        });

        group.MapDelete("/{id:guid}/prints/{printId:guid}", async (Guid id, Guid printId, BrainDbContext db, CancellationToken ct) =>
            await db.Set<VoicePrint>().Where(p => p.Id == printId && p.PersonId == id).ExecuteDeleteAsync(ct) > 0
                ? Results.NoContent()
                : Results.Problem(statusCode: 404, title: "Not found"));

        // Forget every voice sample but keep the person.
        group.MapDelete("/{id:guid}/prints", async (Guid id, PersonRegistry registry, CancellationToken ct) =>
        {
            await registry.PurgePrintsAsync(await registry.GetAsync(id, ct), ct);
            return Results.NoContent();
        });

        group.MapDelete("/{id:guid}", async (Guid id, PersonRegistry registry, CancellationToken ct) =>
        {
            await registry.DeleteAsync(await registry.GetAsync(id, ct), ct);
            return Results.NoContent();
        });
    }
}
