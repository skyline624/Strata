using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Modules.Audio;

/// <summary>Reference voices an account uploaded for voice cloning, and the engine's built-in voices.</summary>
public static class VoiceEndpoints
{
    private const long MaxReferenceBytes = 50L << 20;

    public static void MapVoiceEndpoints(this RouteGroupBuilder audio)
    {
        var group = audio.MapGroup("/voices");

        group.MapGet("/", async (BrainDbContext db, CancellationToken ct) =>
            (await db.Set<ReferenceVoice>().OrderBy(v => v.Name).ToListAsync(ct)).Select(ToDto));

        group.MapGet("/builtin", async (AudioEngineClient engine, ICurrentAccount current, CancellationToken ct) =>
            (await engine.ListVoicesAsync(current.AccountId!.Value, ct)).Select(v => new BuiltinVoiceDto(v.Id, v.Language, v.Model, v.Cloning)));

        group.MapPost("/", async (HttpRequest request, BrainDbContext db, ICurrentAccount current, IOptions<BrainOptions> brain, TimeProvider time, CancellationToken ct) =>
        {
            AudioErrors.AllowBody(request, MaxReferenceBytes + (1 << 20));
            if (!request.HasFormContentType)
            {
                throw new AudioException(400, "Send the voice as multipart/form-data.");
            }

            var form = await request.ReadFormAsync(ct);
            if (!string.Equals(form["consent"], "true", StringComparison.OrdinalIgnoreCase))
            {
                throw new AudioException(400, "Consent is required: confirm you may use this voice.");
            }

            var name = PersonRegistry.CleanName(form["name"]);
            var text = form["text"].ToString().Trim();
            if (text.Length is 0 or > 1000)
            {
                throw new AudioException(400, "Give the exact transcript of the clip (1 to 1000 characters).");
            }

            if (form.Files.GetFile("file") is not { Length: > 0 and <= MaxReferenceBytes } file)
            {
                throw new AudioException(400, "The 'file' part is missing, empty or larger than 50 MB.");
            }

            var accountId = current.AccountId!.Value;
            var extension = Path.GetExtension(file.FileName);
            if (extension.Length is 0 or > 8 || !extension.Skip(1).All(char.IsAsciiLetterOrDigit))
            {
                extension = ".bin";
            }

            var dir = Path.Combine(brain.Value.DataDir, "voices", accountId.ToString());
            Directory.CreateDirectory(dir);
            var path = Path.Combine(dir, Guid.NewGuid().ToString("N") + extension);
            await using (var target = File.Create(path))
            {
                await file.CopyToAsync(target, ct);
            }

            var now = time.GetUtcNow();
            var voice = new ReferenceVoice
            {
                AccountId = accountId,
                Name = name,
                Text = text,
                Language = form["language"].ToString() is { Length: > 0 } language ? language : "en",
                FilePath = path,
                DurationSeconds = Wav.Duration(path) ?? 0,
                ConsentAt = now,
                CreatedAt = now,
            };
            db.Add(voice);
            await db.SaveChangesAsync(ct);
            return Results.Created($"/api/audio/voices/{voice.Id}", ToDto(voice));
        });

        group.MapGet("/{id:guid}/audio", async (Guid id, BrainDbContext db, CancellationToken ct) =>
            await db.Set<ReferenceVoice>().FirstOrDefaultAsync(v => v.Id == id, ct) is { } voice && File.Exists(voice.FilePath)
                ? Results.File(voice.FilePath, TranscriptionEndpoints.ContentType(voice.FilePath), enableRangeProcessing: true)
                : Results.Problem(statusCode: 404, title: "Not found"));

        group.MapDelete("/{id:guid}", async (Guid id, BrainDbContext db, CancellationToken ct) =>
        {
            if (await db.Set<ReferenceVoice>().FirstOrDefaultAsync(v => v.Id == id, ct) is not { } voice)
            {
                return Results.Problem(statusCode: 404, title: "Not found");
            }

            db.Remove(voice);
            await db.SaveChangesAsync(ct);
            TranscriptionEndpoints.TryDelete(voice.FilePath);
            return Results.NoContent();
        });
    }

    private static ReferenceVoiceDto ToDto(ReferenceVoice v) => new(v.Id, v.Name, v.Text, v.Language, v.DurationSeconds, v.ConsentAt, v.CreatedAt);
}
