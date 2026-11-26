using System.Collections.Concurrent;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Modules.Llm.Http;
using ListModelsRequest = ServeurIa.Contracts.Llm.V1.ListModelsRequest;
using LlmGrpc = ServeurIa.Contracts.Llm.V1.Llm;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary>A model a caller can name. Capabilities are null until a running engine has reported them.</summary>
public sealed record PublicModel(string Id, string EngineId, uint? ContextLength = null, bool? Vision = null, bool? Tools = null, bool? Reasoning = null);

/// <summary>
/// Where a request goes. <see cref="ModelId"/> is the manifest model the scheduler should load (null: any).
/// <see cref="Dynamic"/>: the engine declares no models, so the id is checked against what it reports once it runs.
/// </summary>
public sealed record ModelRoute(string Model, string EngineId, string? ModelId, bool Dynamic);

/// <summary>
/// Maps the requested model to an engine: manifest models of the enabled LLM engines the active profile allows,
/// plus what running engines report and the aliases of the <c>llm.aliases</c> setting.
/// </summary>
public sealed class ModelRouter(
    IEngineCatalog catalog,
    IEngineSupervisor supervisor,
    IProfileService profiles,
    ISettingsStore settings)
{
    public const string Module = "llm";
    public const string AliasesKey = "llm.aliases";
    public const string DefaultModelKey = "llm.defaultModel";
    public const string TranslationModelKey = "llm.translationModel";

    private static readonly TimeSpan ListDeadline = TimeSpan.FromSeconds(3);

    // What each running instance reported; instances are immutable once started, so one ask is enough.
    private readonly ConcurrentDictionary<Guid, IReadOnlyList<PublicModel>> _reported = new();

    public async Task<IReadOnlyList<PublicModel>> ListAsync(CancellationToken ct) => (await ListWithDefaultAsync(ct)).Models;

    private async Task<(IReadOnlyList<PublicModel> Models, PublicModel? Preferred)> ListWithDefaultAsync(CancellationToken ct)
    {
        var engines = await AllowedEnginesAsync(ct);
        var models = new Dictionary<string, PublicModel>(StringComparer.Ordinal);
        foreach (var engine in engines)
        {
            foreach (var spec in engine.Models)
            {
                models.TryAdd(spec.Id, new PublicModel(spec.Id, engine.Id));
            }
        }

        foreach (var model in await ReportedAsync(engines, ct))
        {
            models[model.Id] = model;
        }

        foreach (var (alias, target) in await AliasesAsync(ct))
        {
            if (!models.ContainsKey(alias) && models.TryGetValue(target, out var known))
            {
                models[alias] = known with { Id = alias };
            }
        }

        var configured = await settings.GetAsync<string>(DefaultModelKey, ct);
        var preferred = configured is not null && models.TryGetValue(configured, out var match)
            && engines.Any(e => e.Id == match.EngineId && e.Installed) ? match : null;
        return ([.. models.Values.OrderByDescending(m => m == preferred).ThenBy(m => m.Id, StringComparer.Ordinal)], preferred);
    }

    /// <summary>Resolves an already loaded model allowed by the active profile.</summary>
    public async Task<ModelRoute?> ResolveReadyAsync(IReadOnlyList<PlacedInstance> placed, CancellationToken ct)
    {
        if (!placed.Any(i => i.State == InstanceState.Ready))
        {
            return null;
        }

        var engines = await AllowedEnginesAsync(ct);
        var profile = await profiles.GetActiveAsync(ct);
        foreach (var instance in placed.Where(i => i.State == InstanceState.Ready && profile.AllowsAll(i.EngineId, i.Gpus))
                     .OrderBy(i => i.Leases >= i.MaxConcurrency).ThenByDescending(i => i.LastUsedAt))
        {
            if (engines.FirstOrDefault(e => e.Id == instance.EngineId && e.Installed) is not { } engine)
            {
                continue;
            }

            if (instance.ModelId is { Length: > 0 } model)
            {
                return new ModelRoute(model, engine.Id, model, false);
            }

            if (supervisor.Instances.FirstOrDefault(i => i.Id == instance.Id && i.State == InstanceState.Ready) is { } running)
            {
                var reported = await ReportedByAsync(running, ct);
                if (reported.Count > 0)
                {
                    return new ModelRoute(reported[0].Id, engine.Id, null, false);
                }
            }

            if (engine.Models is [var onlyModel])
            {
                return new ModelRoute(onlyModel.Id, engine.Id, null, false);
            }
        }

        return null;
    }

    /// <param name="model">The requested model; null picks the first one available.</param>
    public async Task<ModelRoute> ResolveAsync(string? model, CancellationToken ct)
    {
        var engines = await AllowedEnginesAsync(ct);
        if (string.IsNullOrWhiteSpace(model))
        {
            var all = await ListAsync(ct);
            return all.Count > 0
                ? await ResolveAsync(all[0].Id, ct)
                : engines.FirstOrDefault(e => e.Models.Count == 0) is { } dynamic
                    ? new ModelRoute("", dynamic.Id, null, true)
                    : throw new LlmApiException(StatusCodes.Status503ServiceUnavailable, "No language model is available.");
        }

        if ((await AliasesAsync(ct)).TryGetValue(model, out var target))
        {
            model = target;
        }

        foreach (var engine in engines)
        {
            if (engine.Models.Any(m => m.Id == model))
            {
                return new ModelRoute(model, engine.Id, model, false);
            }
        }

        if ((await ReportedAsync(engines, ct)).FirstOrDefault(m => m.Id == model) is { } reported)
        {
            return new ModelRoute(model, reported.EngineId, null, false);
        }

        return engines.FirstOrDefault(e => e.Models.Count == 0) is { } open
            ? new ModelRoute(model, open.Id, null, true)
            : throw LlmApiException.ModelNotFound(model);
    }

    /// <summary>
    /// Prefer the configured model unless it is known to be text-only. Otherwise use a confirmed vision model,
    /// then a model whose capabilities are still unknown. Return 409 when every known model is text-only.
    /// </summary>
    public async Task<string> VisionModelAsync(CancellationToken ct)
    {
        var (models, preferred) = await ListWithDefaultAsync(ct);
        return (preferred is { Vision: not false } ? preferred : null)?.Id
            ?? (models.FirstOrDefault(m => m.Vision == true) ?? models.FirstOrDefault(m => m.Vision is null))?.Id
            ?? throw new LlmApiException(StatusCodes.Status409Conflict, "No installed language model can read images.");
    }

    /// <summary>
    /// The LibreTranslate model: the translation override, the configured default, a running model, or the first catalog entry.
    /// </summary>
    public async Task<string?> TranslationModelAsync(CancellationToken ct)
    {
        if (await settings.GetAsync<string>(TranslationModelKey, ct) is { Length: > 0 } configured)
        {
            return configured;
        }

        var (models, preferred) = await ListWithDefaultAsync(ct);
        if (preferred is not null)
        {
            return preferred.Id;
        }

        var running = await ReportedAsync(await AllowedEnginesAsync(ct), ct);
        if (running.Count > 0)
        {
            return running[0].Id;
        }

        return models.Count > 0 ? models[0].Id : null;
    }

    private async Task<IReadOnlyList<EngineManifest>> AllowedEnginesAsync(CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(Module))
        {
            throw new LlmApiException(StatusCodes.Status503ServiceUnavailable, "The LLM module is disabled.");
        }

        var profile = await profiles.GetActiveAsync(ct);
        return
        [
            .. catalog.All.Where(e => e.Module == Module
                && (e.Requirements.Gpus.Min == 0
                    || profile.AllowedEngines.Values.Any(v => v.Contains(Profile.Wildcard) || v.Contains(e.Id)))),
        ];
    }

    private async Task<IReadOnlyDictionary<string, string>> AliasesAsync(CancellationToken ct) =>
        await settings.GetAsync<Dictionary<string, string>>(AliasesKey, ct) ?? [];

    private async Task<IReadOnlyList<PublicModel>> ReportedAsync(IReadOnlyList<EngineManifest> engines, CancellationToken ct)
    {
        var ready = supervisor.Instances
            .Where(i => i.State == InstanceState.Ready && engines.Any(e => e.Id == i.EngineId))
            .ToList();
        foreach (var gone in _reported.Keys.Where(id => supervisor.Instances.All(i => i.Id != id)).ToList())
        {
            _reported.TryRemove(gone, out _);
        }

        var lists = await Task.WhenAll(ready.Select(i => ReportedByAsync(i, ct)));
        return [.. lists.SelectMany(l => l)];
    }

    private async Task<IReadOnlyList<PublicModel>> ReportedByAsync(EngineInstance instance, CancellationToken ct)
    {
        if (_reported.TryGetValue(instance.Id, out var cached))
        {
            return cached;
        }

        try
        {
            using var channel = UdsChannelFactory.Create(instance.SocketPath);
            var reply = await new LlmGrpc.LlmClient(channel).ListModelsAsync(new ListModelsRequest(), deadline: DateTime.UtcNow + ListDeadline, cancellationToken: ct);
            var models = reply.Models
                .Select(m => new PublicModel(m.Id, instance.EngineId, m.ContextLength, m.Vision, m.Tools, m.Reasoning))
                .ToList();
            _reported[instance.Id] = models;
            return models;
        }
        catch (Grpc.Core.RpcException)
        {
            // Not answering right now: the manifest still lists what it declares, try again next time.
            return [];
        }
    }
}
