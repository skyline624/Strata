using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Osint;

/// <summary>The routes under <c>/api/osint</c>. The contract is described in <c>docs/modules/osint.md</c>.</summary>
public static class OsintEndpoints
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static void MapOsintEndpoints(this RouteGroupBuilder osint)
    {
        osint.MapGet("/modules", async (OsintService service, CancellationToken ct) =>
            (await service.ModulesAsync(ct)).Select(OsintViews.ToDto));

        var documents = osint.MapGroup("/documents");
        documents.MapGet("/", (string? q, ICurrentAccount current, OsintDocuments archive, CancellationToken ct) =>
            archive.SearchAsync(current.AccountId!.Value, q, ct));
        documents.MapPost("/", (OsintDocumentBody body, ICurrentAccount current, OsintDocuments archive, CancellationToken ct) =>
            archive.AddAsync(current.AccountId!.Value, body.Url, ct));
        documents.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, OsintDocuments archive, CancellationToken ct) =>
        {
            await archive.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });

        var scans = osint.MapGroup("/scans");

        scans.MapPost("/", async (StartScanBody body, ICurrentAccount current, OsintService service, CancellationToken ct) =>
        {
            var scan = await service.StartAsync(Caller(current), body, ct);
            return Results.Accepted($"/api/osint/scans/{scan.Id}", OsintViews.ToDto(scan));
        });

        scans.MapGet("/", async (string? state, int? limit, int? offset, ICurrentAccount current, OsintService service, CancellationToken ct) =>
            (await service.ListAsync(current.AccountId!.Value, state, limit, offset, ct)).Select(OsintViews.ToDto));

        scans.MapGet("/{id:guid}", async (Guid id, ICurrentAccount current, OsintService service, CancellationToken ct) =>
            OsintViews.ToDto(await service.GetAsync(current.AccountId!.Value, id, ct)));

        scans.MapPost("/{id:guid}/stop", async (Guid id, ICurrentAccount current, OsintService service, CancellationToken ct) =>
            Results.Accepted($"/api/osint/scans/{id}", OsintViews.ToDto(await service.StopAsync(current.AccountId!.Value, id, ct))));

        scans.MapDelete("/{id:guid}", async (Guid id, ICurrentAccount current, OsintService service, CancellationToken ct) =>
        {
            await service.DeleteAsync(current.AccountId!.Value, id, ct);
            return Results.NoContent();
        });

        scans.MapGet("/{id:guid}/results", async (Guid id, string? type, int? limit, int? offset, ICurrentAccount current, OsintService service, CancellationToken ct) =>
            await service.ResultsAsync(current.AccountId!.Value, id, type, limit, offset, ct));

        scans.MapGet("/{id:guid}/export", async (Guid id, string? format, ICurrentAccount current, OsintService service, CancellationToken ct) =>
        {
            var kind = (format ?? "json").ToLowerInvariant();
            if (kind is not ("json" or "csv"))
            {
                throw new OsintException(400, "The format is json or csv.");
            }

            var (scan, findings) = await service.ExportAsync(current.AccountId!.Value, id, kind, ct);
            return kind == "csv"
                ? Results.File(Encoding.UTF8.GetBytes(OsintService.ToCsv(findings)), "text/csv; charset=utf-8", $"osint-{scan.Id:N}.csv")
                : Results.File(JsonSerializer.SerializeToUtf8Bytes(new { scan = OsintViews.ToDto(scan), findings = findings.Select(OsintViews.ToDto) }, Json), "application/json", $"osint-{scan.Id:N}.json");
        });

        // Administrators only: the settings and the audit of every account.
        var admin = osint.MapGroup("").RequireAuthorization(Scopes.Policy(Scopes.Admin));

        admin.MapGet("/settings", (OsintService service, CancellationToken ct) => service.GetSettingsAsync(ct));

        admin.MapPut("/settings", (SettingsBody body, ICurrentAccount current, OsintService service, CancellationToken ct) =>
            service.UpdateSettingsAsync(current.AccountId!.Value, body, ct));

        admin.MapGet("/audit", async (Guid? accountId, string? action, int? limit, int? offset, OsintService service, CancellationToken ct) =>
            (await service.AuditAsync(accountId, action, limit, offset, ct)).Select(OsintViews.ToDto));
    }

    private static OsintCaller Caller(ICurrentAccount current) => new(current.AccountId!.Value, current.Role ?? AccountRole.User);
}
