using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

internal sealed record GuidedShot(string Id, string Prompt, Guid SequenceId);
internal sealed record GuidedRun(Guid Id, GuidedShot[] Shots, int Position = 0, bool Paused = false, string? Error = null);
internal sealed record GuidedInput(string Id, string Prompt);
internal sealed record GuidedControl(Guid RunId, bool Paused);

internal sealed class GuidedDirector(IServiceScopeFactory scopes, SequenceService sequences, ILogger<GuidedDirector> log) : BackgroundService
{
    // This key is outside the public editable draft namespace.
    private const string Key = "director/run";
    private readonly SemaphoreSlim gate = new(1);

    internal static void Map(RouteGroupBuilder video)
    {
        video.MapGet("/guided", async (ICurrentAccount account, BrainDbContext db, CancellationToken ct) =>
        {
            var row = await db.Set<ProjectDraft>().OwnedBy(account.AccountId!.Value).FirstOrDefaultAsync(x => x.Key == Key, ct);
            return Results.Ok(row is null ? null : Read(row));
        });
        video.MapPost("/guided", async (GuidedInput[] shots, ICurrentAccount account, GuidedDirector d, CancellationToken ct) =>
        {
            if (shots.Length is 0 or > 64 || shots.Any(s => s is null || string.IsNullOrWhiteSpace(s.Id) || s.Id.Length > 128 ||
                string.IsNullOrWhiteSpace(s.Prompt) || s.Prompt.Length > 8000) || shots.Select(s => s.Id).Distinct().Count() != shots.Length)
                throw new VideoException(400, "Découpage invalide.");
            return await d.Change(account.AccountId!.Value, prior =>
            {
                if (prior is not null && prior.Position < prior.Shots.Length) throw new VideoException(409, "Une réalisation est déjà en cours.");
                return new(Guid.NewGuid(), shots.Select(s => new GuidedShot(s.Id, s.Prompt, Guid.NewGuid())).ToArray());
            }, ct);
        });
        video.MapPost("/guided/control", (GuidedControl command, ICurrentAccount account, GuidedDirector d, CancellationToken ct) =>
            d.Change(account.AccountId!.Value, run =>
            {
                if (run is null || run.Id != command.RunId) throw new VideoException(409, "Cette réalisation a changé.");
                if (run.Error is not null && !command.Paused)
                    run.Shots[run.Position] = run.Shots[run.Position] with { SequenceId = Guid.NewGuid() };
                return run with { Paused = command.Paused, Error = command.Paused ? run.Error : null };
            }, ct));
    }

    private static GuidedRun Read(ProjectDraft row) => JsonSerializer.Deserialize<GuidedRun>(row.Content)!;

    private async Task<GuidedRun> Change(Guid owner, Func<GuidedRun?, GuidedRun> change, CancellationToken ct)
    {
        await gate.WaitAsync(ct);
        try
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var row = await db.Set<ProjectDraft>().OwnedBy(owner).FirstOrDefaultAsync(x => x.Key == Key, ct);
            var run = change(row is null ? null : Read(row));
            if (row is null) db.Add(row = new ProjectDraft { AccountId = owner, Key = Key, Content = "" });
            row.Content = JsonSerializer.Serialize(run);
            row.Revision++;
            await db.SaveChangesAsync(ct);
            return run;
        }
        finally { gate.Release(); }
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromSeconds(2));
        while (await timer.WaitForNextTickAsync(stoppingToken))
        {
            await gate.WaitAsync(stoppingToken);
            try
            {
                await using var scope = scopes.CreateAsyncScope();
                var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
                var rows = await db.Set<ProjectDraft>().IgnoreQueryFilters().Where(x => x.Key == Key).ToListAsync(stoppingToken);
                foreach (var row in rows)
                {
                    var run = Read(row);
                    if (run.Paused || run.Position >= run.Shots.Length) continue;
                    var shot = run.Shots[run.Position];
                    var seq = await db.Set<Sequence>().OwnedBy(row.AccountId).AsNoTracking().FirstOrDefaultAsync(x => x.Id == shot.SequenceId, stoppingToken);
                    if (seq is null)
                    {
                        try { await sequences.StartAsync(row.AccountId, new SequenceBody(Prompt: shot.Prompt), stoppingToken, shot.SequenceId); }
                        catch (VideoException ex) { run = run with { Paused = true, Error = ex.Message }; }
                    }
                    else if (seq.State == JobState.Succeeded) run = run with { Position = run.Position + 1 };
                    else if (seq.State is JobState.Failed or JobState.Cancelled)
                        run = run with { Paused = true, Error = seq.Error ?? "Prise interrompue." };
                    else continue;
                    row.Content = JsonSerializer.Serialize(run);
                    row.Revision++;
                    await db.SaveChangesAsync(stoppingToken);
                }
            }
            catch (Exception ex) when (!stoppingToken.IsCancellationRequested) { log.LogError(ex, "Guided film dispatch failed"); }
            finally { gate.Release(); }
        }
    }
}
