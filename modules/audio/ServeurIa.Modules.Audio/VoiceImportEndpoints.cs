using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Audio;

/// <summary>
/// Admin only. <c>POST /api/audio/persons/import</c> (multipart: <c>manifest</c> JSON + one WAV part per clip, dry-run unless <c>?apply=true</c>),
/// <c>GET .../import/validation</c> (leave-one-out) and <c>DELETE .../import</c> (rollback by Source prefix).
/// </summary>
public static class VoiceImportEndpoints
{
    private const long MaxRequestBytes = 300L << 20;

    public static void MapVoiceImportEndpoints(this RouteGroupBuilder audio)
    {
        var group = audio.MapGroup("/persons/import").RequireAuthorization(Scopes.Policy(Scopes.Admin));

        group.MapPost("/", async (HttpRequest request, bool? apply, VoiceImportService import, CancellationToken ct) =>
        {
            var form = await AudioErrors.ReadFormAsync(request, MaxRequestBytes, ct);
            ImportManifest? manifest;
            try
            {
                manifest = JsonSerializer.Deserialize<ImportManifest>(form["manifest"].ToString(), JsonSerializerOptions.Web);
            }
            catch (JsonException)
            {
                manifest = null;
            }

            return Results.Ok(await import.ImportAsync(
                manifest ?? throw new AudioException(400, "The 'manifest' field is missing or is not valid JSON."),
                form.Files,
                apply ?? false,
                ct));
        });

        group.MapGet("/validation", async (Guid? account, double? threshold, double? margin, VoiceImportService import, CancellationToken ct) =>
            Results.Ok(await import.ValidateAsync(account, threshold, margin, ct)));

        group.MapDelete("/", async (Guid? account, string? sourcePrefix, bool? deleteEmptyPersons, VoiceImportService import, CancellationToken ct) =>
            Results.Ok(await import.RollbackAsync(account, sourcePrefix, deleteEmptyPersons ?? false, ct)));
    }
}
