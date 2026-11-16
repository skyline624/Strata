using System.Runtime.CompilerServices;
using Microsoft.AspNetCore.Mvc;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Models;
using ServeurIa.Core.Modules;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Brain.Endpoints;

public sealed record ModulesBody(IReadOnlyList<string> Enabled);

/// <summary>Body of profile creation and replacement; no <c>AllowedEngines</c> means every engine on every card.</summary>
public sealed record ProfileBody(string? Name, string? EngineArgsProfile = null, Dictionary<string, string[]>? AllowedEngines = null);

/// <summary>Admin API of the engine runtime: host, engines, scheduler, modules, profiles, configuration.</summary>
public static class EngineRuntimeEndpoints
{
    private const int MaxConfigBytes = 1024 * 1024;

    /// <summary>
    /// Maps everything under <c>/api</c>. Reads need a signed-in console user or an <c>admin</c> key; writes and
    /// the configuration export need an admin. Tests of this API alone (no access pipeline) pass <c>authorize: false</c>.
    /// </summary>
    public static IEndpointRouteBuilder MapEngineRuntimeEndpoints(this IEndpointRouteBuilder endpoints, bool authorize = true)
    {
        var read = endpoints.MapGroup("/api").WithTags("Engine runtime");
        var write = endpoints.MapGroup("/api").WithTags("Engine runtime");
        if (authorize)
        {
            read.RequireConsoleOrAdmin();
            write.RequireScope(Scopes.Admin);
        }

        read.MapGet("/host", (IHostProbe probe, CancellationToken ct) => probe.ProbeAsync(ct));

        read.MapGet("/engines", (IEngineCatalog catalog) =>
            catalog.All.Select(e => new EngineView(e.Id, e.Module, e.Version, e.Requirements, [.. e.Profiles.Keys], [.. e.Models.Select(m => m.Id)], e.Installed)));
        write.MapPost("/engines/{id}/install", async (string id, EngineInstallRequest? request, IEngineInstaller installer, ICurrentAccount current, CancellationToken ct) =>
        {
            try
            {
                var taskId = await installer.StartAsync(id, request ?? new EngineInstallRequest(), current.AccountId!.Value, ct);
                return Results.Accepted($"/api/tasks/{taskId}", new TaskStarted(taskId));
            }
            catch (EngineInstallException e)
            {
                return Results.Problem(e.Message, statusCode: e.Status);
            }
        });
        read.MapGet("/engines/problems", (IEngineCatalog catalog) => (catalog as DirectoryEngineCatalog)?.Problems ?? []);

        read.MapGet("/scheduler", (IScheduler scheduler, IEngineSupervisor supervisor) => SchedulerView.From(scheduler.Snapshot, supervisor));
        read.MapGet("/scheduler/events", (IScheduler scheduler, IEngineSupervisor supervisor, CancellationToken ct) =>
            TypedResults.ServerSentEvents(Views(scheduler, supervisor, ct)));

        read.MapGet("/scheduler/settings", async (ISettingsStore settings, CancellationToken ct) =>
            new SchedulerSettings(await settings.GetAsync<int?>(IdlePolicy.SettingKey, ct) ?? IdlePolicy.DefaultTimeoutSeconds));
        write.MapPut("/scheduler/settings", async (SchedulerSettings body, ISettingsStore settings, [FromServices] BrainDbContext db, ICurrentAccount current, TimeProvider time, CancellationToken ct) =>
        {
            if (body.IdleTimeoutSeconds is < 0 or > IdlePolicy.MaxTimeoutSeconds)
            {
                return Results.Problem($"idleTimeoutSeconds must be between 0 (never) and {IdlePolicy.MaxTimeoutSeconds}", statusCode: StatusCodes.Status400BadRequest);
            }

            await settings.SetAsync<int?>(IdlePolicy.SettingKey, body.IdleTimeoutSeconds, ct);
            db.Audit(time, current.AccountId, "scheduler.idle-timeout", body.IdleTimeoutSeconds.ToString(System.Globalization.CultureInfo.InvariantCulture));
            await db.SaveChangesAsync(ct);
            return Results.Ok(body);
        });
        write.MapPost("/scheduler/instances/{id:guid}/stop", async (Guid id, IScheduler scheduler, [FromServices] BrainDbContext db, ICurrentAccount current, TimeProvider time, CancellationToken ct) =>
        {
            var engineId = scheduler.Snapshot.Instances.FirstOrDefault(i => i.Id == id)?.EngineId;
            switch (await scheduler.StopInstanceAsync(id, ct))
            {
                case StopOutcome.NotFound:
                    return Results.NotFound();
                case StopOutcome.InUse:
                    return Results.Problem("the engine is in use; it can be stopped when its requests finish", statusCode: StatusCodes.Status409Conflict);
                default:
                    db.Audit(time, current.AccountId, "scheduler.stop", $"{engineId} {id}");
                    await db.SaveChangesAsync(ct);
                    return Results.Accepted();
            }
        });

        read.MapGet("/modules", ListModulesAsync);
        write.MapPut("/modules", (ModulesBody body, IProfileService profiles, IEngineCatalog catalog, IEnumerable<IBrainModule> modules, CancellationToken ct) =>
            Guard(async () =>
            {
                await profiles.SetEnabledModulesAsync(body.Enabled, ct);
                return Results.Ok(await ListModulesAsync(profiles, catalog, modules, ct));
            }));
        write.MapPost("/modules/{id}/selftest", async (string id, IEngineCatalog catalog, IModelStore models, IEnumerable<IBrainModule> modules, CancellationToken ct) =>
            KnownModules(catalog, modules).Contains(id) ? Results.Ok(await SelfTestAsync(id, catalog, models, ct)) : Results.NotFound());

        MapProfiles(read.MapGroup("/profiles"), write.MapGroup("/profiles"));

        write.MapGet("/config/export", async (IProfileService profiles, CancellationToken ct) =>
            Results.Text(await profiles.ExportYamlAsync(ct), "application/yaml"));
        write.MapPost("/config/import", (HttpRequest request, ProfileActivator activator, CancellationToken ct) =>
            Guard(async () =>
            {
                if (request.ContentLength > MaxConfigBytes)
                {
                    return Results.Problem("configuration is too large", statusCode: StatusCodes.Status413PayloadTooLarge);
                }

                using var reader = new StreamReader(request.Body);
                await activator.ImportAsync(await reader.ReadToEndAsync(ct), ct);
                return Results.NoContent();
            }));

        return endpoints;
    }

    private static void MapProfiles(RouteGroupBuilder read, RouteGroupBuilder write)
    {
        read.MapGet("/", async (IProfileService profiles, CancellationToken ct) =>
        {
            var active = (await profiles.GetActiveAsync(ct)).Name;
            return (await profiles.ListAsync(ct)).Select(p => ProfileView.From(p, active));
        });

        read.MapGet("/{name}", async (string name, IProfileService profiles, CancellationToken ct) =>
            await profiles.GetAsync(name, ct) is { } profile
                ? Results.Ok(ProfileView.From(profile, (await profiles.GetActiveAsync(ct)).Name))
                : Results.NotFound());

        write.MapPost("/", (ProfileBody body, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                var profile = ToProfile(body);
                if (await profiles.GetAsync(profile.Name, ct) is not null)
                {
                    return Results.Problem($"profile '{profile.Name}' already exists", statusCode: StatusCodes.Status409Conflict);
                }

                await profiles.SaveAsync(profile, ct);
                return Results.Created($"/api/profiles/{profile.Name}", ProfileView.From(profile, (await profiles.GetActiveAsync(ct)).Name));
            }));

        write.MapPut("/{name}", (string name, ProfileBody body, IProfileService profiles, CancellationToken ct) =>
            Guard(async () =>
            {
                var profile = ToProfile(body);
                if (profile.Name != name)
                {
                    return Results.Problem("the name in the body must match the URL", statusCode: StatusCodes.Status400BadRequest);
                }

                if (await profiles.GetAsync(name, ct) is null)
                {
                    return Results.NotFound();
                }

                await profiles.SaveAsync(profile, ct);
                return Results.Ok(ProfileView.From(profile, (await profiles.GetActiveAsync(ct)).Name));
            }));

        write.MapDelete("/{name}", (string name, IProfileService profiles, CancellationToken ct) =>
            Guard(async () => await profiles.DeleteAsync(name, ct) ? Results.NoContent() : Results.NotFound()));

        write.MapPost("/{name}/activate", (string name, ProfileActivator activator, CancellationToken ct) =>
            Guard(async () =>
            {
                await activator.ActivateAsync(name, ct);
                return Results.Ok(new { active = name });
            }));
    }

    private static Profile ToProfile(ProfileBody body)
    {
        var name = body.Name ?? "";
        return new Profile(
            name,
            body.EngineArgsProfile ?? name,
            body.AllowedEngines is null
                ? Profile.Normal.AllowedEngines
                : body.AllowedEngines.ToDictionary(kv => kv.Key, kv => (IReadOnlyList<string>)(kv.Value ?? [])));
    }

    private static IReadOnlyList<string> KnownModules(IEngineCatalog catalog, IEnumerable<IBrainModule> modules) =>
        [.. catalog.All.Select(e => e.Module).Concat(modules.Select(m => m.Id)).Distinct().Order(StringComparer.Ordinal)];

    private static async Task<IReadOnlyList<ModuleView>> ListModulesAsync(IProfileService profiles, IEngineCatalog catalog, IEnumerable<IBrainModule> modules, CancellationToken ct)
    {
        var available = KnownModules(catalog, modules);
        var enabled = await profiles.GetEnabledModulesAsync(ct) ?? available; // never configured: all enabled
        return [.. available.Select(id => new ModuleView(id, enabled.Contains(id)))];
    }

    /// <summary>
    /// Cheap readiness check, not a real call: some engine of the module has a valid manifest (it is in the
    /// catalog) and all its models Ready. The end-to-end call comes with the modules.
    /// </summary>
    private static async Task<SelftestResult> SelfTestAsync(string module, IEngineCatalog catalog, IModelStore models, CancellationToken ct)
    {
        var engines = catalog.All.Where(e => e.Module == module).ToList();
        if (engines.Count == 0)
        {
            return new SelftestResult(false, $"no engine declared for module '{module}'");
        }

        var statuses = await models.ListAsync(ct);
        var missing = new List<string>();
        foreach (var engine in engines)
        {
            var notReady = statuses.Where(s => s.EngineId == engine.Id && s.State != ModelState.Ready).Select(s => $"{engine.Id}/{s.ModelId}").ToList();
            if (notReady.Count == 0)
            {
                return new SelftestResult(true, $"engine '{engine.Id}' is valid and its {engine.Models.Count} model(s) are ready");
            }

            missing.AddRange(notReady);
        }

        return new SelftestResult(false, $"models not ready: {string.Join(", ", missing)}");
    }

    private static async IAsyncEnumerable<SchedulerView> Views(IScheduler scheduler, IEngineSupervisor supervisor, [EnumeratorCancellation] CancellationToken ct)
    {
        await foreach (var snapshot in scheduler.SubscribeAsync(ct))
        {
            yield return SchedulerView.From(snapshot, supervisor);
        }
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
