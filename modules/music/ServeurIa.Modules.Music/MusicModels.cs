using System.Collections.Concurrent;
using Grpc.Core;
using ServeurIa.Contracts.Music.V1;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Profiles;
using ServeurIa.Infrastructure.Engines;
using MusicGrpc = ServeurIa.Contracts.Music.V1.Music;

namespace ServeurIa.Modules.Music;

/// <summary>
/// A song model a caller can name. <see cref="State"/> and <see cref="LicenseAccepted"/> come from the model store (null for a
/// model it does not know); <see cref="Languages"/> and <see cref="MaxSeconds"/> come from the engine and are null until a running
/// engine has reported them.
/// </summary>
public sealed record MusicModel(
    string Id,
    string EngineId,
    string? State,
    bool? LicenseAccepted,
    IReadOnlyList<string>? Languages = null,
    uint? MaxSeconds = null);

/// <summary>The route of a request: the manifest model the scheduler should load, on the engine that declares it.</summary>
public sealed record MusicRoute(string EngineId, string ModelId);

/// <summary>
/// Maps a model id to its engine: manifest models of the music engines the active profile allows, completed with what running
/// engines report (never starting one to ask).
/// </summary>
public sealed class MusicModels(IEngineCatalog catalog, IEngineSupervisor supervisor, IProfileService profiles, IModelStore store)
{
    private static readonly TimeSpan ListDeadline = TimeSpan.FromSeconds(3);

    // What each running instance reported; instances are immutable once started, so one ask is enough.
    private readonly ConcurrentDictionary<Guid, IReadOnlyList<MusicModelInfo>> _reported = new();

    public async Task<IReadOnlyList<MusicModel>> ListAsync(CancellationToken ct)
    {
        var engines = await AllowedEnginesAsync(ct);
        var status = (await store.ListAsync(ct)).ToDictionary(m => (m.EngineId, m.ModelId));
        var reported = await ReportedAsync(engines, ct);
        return
        [
            .. engines
                .Where(e => e.Models.Count > 0)
                .Select(e =>
                {
                    // The first model of a music manifest is the one callers name; the others are the parts it needs (the YuE2 decoder), so
                    // it is only as ready, and as licensed, as all of them together.
                    var parts = e.Models.Select(m => status.GetValueOrDefault((e.Id, m.Id))).ToList();
                    var info = reported.GetValueOrDefault((e.Id, e.Models[0].Id));
                    return new MusicModel(
                        e.Models[0].Id,
                        e.Id,
                        parts.Any(p => p is null) ? null : Combined(parts!).ToString(),
                        parts.Any(p => p is null) ? null : parts.All(p => p!.LicenseAccepted),
                        info?.Languages.ToList(),
                        info?.MaxSeconds);
                })
                .OrderBy(m => m.Id, StringComparer.Ordinal),
        ];
    }

    private static ModelState Combined(IReadOnlyList<ModelStatus> parts) =>
        parts.Any(p => p.State == ModelState.Failed) ? ModelState.Failed
        : parts.Any(p => p.State == ModelState.Downloading) ? ModelState.Downloading
        : parts.Any(p => p.State == ModelState.Verifying) ? ModelState.Verifying
        : parts.All(p => p.State == ModelState.Ready) ? ModelState.Ready
        : ModelState.Pending;

    /// <param name="model">The requested model; null picks the first one available.</param>
    public async Task<MusicRoute> ResolveAsync(string? model, CancellationToken ct)
    {
        var all = await ListAsync(ct);
        var found = string.IsNullOrWhiteSpace(model)
            ? all.Count > 0 ? all[0] : throw new MusicException(503, "No music model is available.")
            : all.FirstOrDefault(m => m.Id == model) ?? throw new MusicException(404, $"Unknown music model '{model}'.");
        return new MusicRoute(found.EngineId, found.Id);
    }

    private async Task<IReadOnlyList<EngineManifest>> AllowedEnginesAsync(CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(MusicModule.ModuleId))
        {
            throw new MusicException(503, "The Music module is disabled.");
        }

        var profile = await profiles.GetActiveAsync(ct);
        return
        [
            .. catalog.All.Where(e => e.Module == MusicModule.ModuleId
                && (e.Requirements.Gpus.Min == 0
                    || profile.AllowedEngines.Values.Any(v => v.Contains(Profile.Wildcard) || v.Contains(e.Id)))),
        ];
    }

    private async Task<Dictionary<(string EngineId, string ModelId), MusicModelInfo>> ReportedAsync(IReadOnlyList<EngineManifest> engines, CancellationToken ct)
    {
        foreach (var gone in _reported.Keys.Where(id => supervisor.Instances.All(i => i.Id != id)).ToList())
        {
            _reported.TryRemove(gone, out _);
        }

        var ready = supervisor.Instances.Where(i => i.State == InstanceState.Ready && engines.Any(e => e.Id == i.EngineId)).ToList();
        var lists = await Task.WhenAll(ready.Select(async i => (i.EngineId, Models: await ReportedByAsync(i, ct))));
        var result = new Dictionary<(string, string), MusicModelInfo>();
        foreach (var (engineId, models) in lists)
        {
            foreach (var model in models)
            {
                result[(engineId, model.Id)] = model;
            }
        }

        return result;
    }

    private async Task<IReadOnlyList<MusicModelInfo>> ReportedByAsync(EngineInstance instance, CancellationToken ct)
    {
        if (_reported.TryGetValue(instance.Id, out var cached))
        {
            return cached;
        }

        try
        {
            using var channel = UdsChannelFactory.Create(instance.SocketPath);
            var reply = await new MusicGrpc.MusicClient(channel).ListModelsAsync(new ListMusicModelsRequest(), deadline: DateTime.UtcNow + ListDeadline, cancellationToken: ct);
            IReadOnlyList<MusicModelInfo> models = [.. reply.Models];
            _reported[instance.Id] = models;
            return models;
        }
        catch (RpcException)
        {
            // Not answering right now: the manifest still lists what it declares, try again next time.
            return [];
        }
    }
}
