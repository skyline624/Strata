using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Modules;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Brain.Endpoints;

public sealed record ModulesBody(IReadOnlyList<string> Enabled);

/// <summary>Admin API of the engine runtime: host, engines, scheduler, modules, profiles, configuration.</summary>
public static class EngineRuntimeEndpoints
{
    private const int MaxConfigBytes = 1024 * 1024;
    private const int LogLinesShown = 20;

    /// <summary>Maps everything under <c>/api</c>. No authorization here: the caller adds it to the returned group.</summary>
    public static RouteGroupBuilder MapEngineRuntimeEndpoints(this IEndpointRouteBuilder endpoints)
    {
        var api = endpoints.MapGroup("/api");

        api.MapGet("/host", (IHostProbe probe, CancellationToken ct) => probe.ProbeAsync(ct));

        api.MapGet("/engines", (IEngineCatalog catalog, IEngineSupervisor supervisor) => new
        {
            engines = catalog.All.Select(e => new
            {
                e.Id,
                e.Module,
                e.Version,
                Runtime = e.Runtime.Kind,
                e.Requirements,
                Profiles = e.Profiles.Keys,
                Models = e.Models.Select(m => m.Id),
            }),
            instances = supervisor.Instances.Select(i => new
            {
                i.Id,
                i.EngineId,
                i.Profile,
                State = i.State,
                Gpus = i.GpuIndexes,
                i.ProcessId,
                i.StartedAt,
                i.ExitCode,
                i.FailureReason,
                RecentLog = i.Log.Snapshot().TakeLast(LogLinesShown),
            }),
            problems = (catalog as EngineCatalog)?.Problems ?? [],
        });

        api.MapGet("/scheduler", (IScheduler scheduler) => scheduler.Snapshot);
        api.MapGet("/scheduler/events", (IScheduler scheduler, CancellationToken ct) =>
            TypedResults.ServerSentEvents(scheduler.SubscribeAsync(ct), "snapshot"));

        api.MapGet("/modules", async (IProfileService profiles, IEngineCatalog catalog, IEnumerable<IBrainModule> modules, CancellationToken ct) =>
        {
            var available = catalog.All.Select(e => e.Module).Concat(modules.Select(m => m.Id)).Distinct().Order(StringComparer.Ordinal).ToList();
            return new { available, enabled = await profiles.GetEnabledModulesAsync(ct) ?? available };
        });
        api.MapPut("/modules", (ModulesBody body, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                await profiles.SetEnabledModulesAsync(body.Enabled, ct);
                return Results.NoContent();
            }));

        MapProfiles(api.MapGroup("/profiles"));

        api.MapGet("/config/export", async (IProfileService profiles, CancellationToken ct) =>
            Results.Text(await profiles.ExportYamlAsync(ct), "application/yaml"));
        api.MapPost("/config/import", (HttpRequest request, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                if (request.ContentLength > MaxConfigBytes)
                {
                    return Results.Problem("configuration is too large", statusCode: StatusCodes.Status413PayloadTooLarge);
                }

                using var reader = new StreamReader(request.Body);
                await profiles.ImportYamlAsync(await reader.ReadToEndAsync(ct), ct);
                return Results.NoContent();
            }));

        return api;
    }

    private static void MapProfiles(RouteGroupBuilder group)
    {
        group.MapGet("/", async (IProfileService profiles, CancellationToken ct) => new
        {
            active = (await profiles.GetActiveAsync(ct)).Name,
            profiles = await profiles.ListAsync(ct),
        });

        group.MapGet("/{name}", async (string name, IProfileService profiles, CancellationToken ct) =>
            await profiles.GetAsync(name, ct) is { } profile ? Results.Ok(profile) : Results.NotFound());

        group.MapPost("/", (Profile profile, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                if (await profiles.GetAsync(profile.Name, ct) is not null)
                {
                    return Results.Problem($"profile '{profile.Name}' already exists", statusCode: StatusCodes.Status409Conflict);
                }

                await profiles.SaveAsync(profile, ct);
                return Results.Created($"/api/profiles/{profile.Name}", profile);
            }));

        group.MapPut("/{name}", (string name, Profile profile, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                if (profile.Name != name)
                {
                    return Results.Problem("the name in the body must match the URL", statusCode: StatusCodes.Status400BadRequest);
                }

                if (await profiles.GetAsync(name, ct) is null)
                {
                    return Results.NotFound();
                }

                await profiles.SaveAsync(profile, ct);
                return Results.Ok(profile);
            }));

        group.MapDelete("/{name}", (string name, IProfileService profiles, CancellationToken ct) =>
            Guard(async () => await profiles.DeleteAsync(name, ct) ? Results.NoContent() : Results.NotFound()));

        group.MapPost("/{name}/activate", (string name, ProfileActivator activator, CancellationToken ct) =>
            Guard(async () =>
            {
                await activator.ActivateAsync(name, ct);
                return Results.Ok(new { active = name });
            }));
    }

    private static async Task<IResult> Guard(Func<Task<IResult>> action)
    {
        try
        {
            return await action();
        }
        catch (ArgumentException e)
        {
            return Results.Problem(e.Message, statusCode: StatusCodes.Status400BadRequest);
        }
        catch (KeyNotFoundException e)
        {
            return Results.Problem(e.Message, statusCode: StatusCodes.Status404NotFound);
        }
        catch (InvalidOperationException e)
        {
            return Results.Problem(e.Message, statusCode: StatusCodes.Status409Conflict);
        }
    }
}
