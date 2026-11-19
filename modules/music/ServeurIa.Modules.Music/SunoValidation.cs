using System.Diagnostics;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Music;

internal sealed record SunoProposal(string? Style, string? Lyrics, string? Exclude);

internal sealed record CompareProposal(Guid Reference, Guid Take, SunoProposal Proposal);

internal static class SunoValidation
{
    internal static async Task<IResult> ValidateAsync(SunoProposal body, CancellationToken ct)
    {
        if (TooLarge(body)) return Results.BadRequest();
        return await RunAsync("validate", new { style = body.Style ?? "", paroles = body.Lyrics ?? "", exclure = body.Exclude ?? "" }, ct);
    }

    internal static async Task<IResult> CompareAsync(CompareProposal body, ICurrentAccount current, ITaskService tasks, CancellationToken ct)
    {
        if (body.Proposal is null || TooLarge(body.Proposal)) return Results.BadRequest();
        async Task<JsonElement> Fiche(Guid id)
        {
            var task = await tasks.GetAsync(id, ct);
            if (task?.AccountId != current.AccountId || task?.Kind != "listen" || task.ResultJson is null)
                throw new MusicException(404, "Analyse introuvable.");
            return JsonSerializer.Deserialize<JsonElement>(task.ResultJson).GetProperty("fiche");
        }
        var p = body.Proposal;
        return await RunAsync("compare", new
        {
            reference = await Fiche(body.Reference),
            prise = await Fiche(body.Take),
            proposition = new { style = p.Style, paroles = p.Lyrics, exclure = p.Exclude }
        }, ct);
    }

    private static bool TooLarge(SunoProposal body) =>
        body.Style?.Length > 4000 || body.Lyrics?.Length > 20000 || body.Exclude?.Length > 4000;

    private static async Task<IResult> RunAsync(string operation, object payload, CancellationToken ct)
    {
        var start = new ProcessStartInfo(OperatingSystem.IsWindows() ? "python" : "python3")
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            StandardInputEncoding = new System.Text.UTF8Encoding(false),
            CreateNoWindow = true,
        };
        start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "listening", "validate.py"));
        start.ArgumentList.Add(operation);
        start.Environment["PYTHONUTF8"] = "1";
        using var process = Process.Start(start) ?? throw new InvalidOperationException("Validateur Suno indisponible.");
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        try
        {
            var output = process.StandardOutput.ReadToEndAsync(timeout.Token);
            var json = JsonSerializer.Serialize(payload);
            await process.StandardInput.WriteAsync(json.AsMemory(), timeout.Token);
            process.StandardInput.Close();
            await process.WaitForExitAsync(timeout.Token);
            var result = await output;
            if (process.ExitCode != 0) throw new InvalidOperationException("La validation Suno a échoué.");
            return Results.Content(result, "application/json");
        }
        finally
        {
            if (!process.HasExited) process.Kill(entireProcessTree: true);
        }
    }
}
