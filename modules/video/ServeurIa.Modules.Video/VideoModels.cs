using System.Collections.Concurrent;
using Grpc.Core;
using ServeurIa.Contracts.Video.V1;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Profiles;
using ServeurIa.Infrastructure.Engines;
using VideoGrpc = ServeurIa.Contracts.Video.V1.Video;

namespace ServeurIa.Modules.Video;

/// <summary>
/// A video model a caller can name. <see cref="State"/> and <see cref="LicenseAccepted"/> come from the model store
/// (null for a model it does not know); the rest comes from the engine and is null until a running engine has reported it.
/// </summary>
public sealed record VideoModel(
    string Id,
    string EngineId,
    string? State,
    bool? LicenseAccepted,
    IReadOnlyList<string>? Modes = null,
    string? FrameGrid = null,
    uint? DefaultFps = null,
    bool? Turbo = null,
    bool? Loras = null);

/// <summary>The route of a request: the manifest model the scheduler should load, on the engine that declares it.</summary>
public sealed record VideoRoute(string EngineId, string ModelId);

/// <summary>
/// Maps a model id to its engine: manifest models of the video engines the active profile allows, completed with what
/// running engines report (never starting one to ask).
/// </summary>
public sealed class VideoModels(IEngineCatalog catalog, IEngineSupervisor supervisor, IProfileService profiles, IModelStore store)
{
    public const string Module = "video";

    private static readonly TimeSpan ListDeadline = TimeSpan.FromSeconds(3);

    // What each running instance reported; instances are immutable once started, so one ask is enough.
    private readonly ConcurrentDictionary<Guid, IReadOnlyList<VideoModelInfo>> _reported = new();

    public async Task<IReadOnlyList<VideoModel>> ListAsync(CancellationToken ct)
    {
        var engines = await AllowedEnginesAsync(ct);
        var status = (await store.ListAsync(ct)).ToDictionary(m => (m.EngineId, m.ModelId));
        var reported = await ReportedAsync(engines, ct);
        return
        [
            .. engines
                .SelectMany(e => e.Models.Select(m => (Engine: e, Model: m)))
                .Select(x =>
                {
                    var known = status.GetValueOrDefault((x.Engine.Id, x.Model.Id));
                    var info = reported.GetValueOrDefault((x.Engine.Id, x.Model.Id));
                    return new VideoModel(
                        x.Model.Id,
                        x.Engine.Id,
                        known?.State.ToString(),
                        known?.LicenseAccepted,
                        info?.Modes.Select(m => m.ToString().ToLowerInvariant()).ToList(),
                        info?.FrameGrid,
                        info?.DefaultFps,
                        info?.Turbo,
                        info?.Loras);
                })
                .OrderBy(m => m.Id, StringComparer.Ordinal),
        ];
    }

    /// <param name="model">The requested model; null picks the first one available.</param>
    public async Task<VideoRoute> ResolveAsync(string? model, CancellationToken ct)
    {
        var all = await ListAsync(ct);
        if (string.IsNullOrWhiteSpace(model))
        {
            return all.Count > 0 ? new VideoRoute(all[0].EngineId, all[0].Id) : throw new VideoException(503, "No video model is available.");
        }

        return all.FirstOrDefault(m => m.Id == model) is { } found
            ? new VideoRoute(found.EngineId, found.Id)
            : throw new VideoException(404, $"Unknown video model '{model}'.");
    }

    private async Task<IReadOnlyList<EngineManifest>> AllowedEnginesAsync(CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(Module))
        {
            throw new VideoException(503, "The Video module is disabled.");
        }

        var profile = await profiles.GetActiveAsync(ct);
        return
        [
            .. catalog.All.Where(e => e.Module == Module
                && (e.Requirements.Gpus.Min == 0
                    || profile.AllowedEngines.Values.Any(v => v.Contains(Profile.Wildcard) || v.Contains(e.Id)))),
        ];
    }

    private async Task<Dictionary<(string EngineId, string ModelId), VideoModelInfo>> ReportedAsync(IReadOnlyList<EngineManifest> engines, CancellationToken ct)
    {
        foreach (var gone in _reported.Keys.Where(id => supervisor.Instances.All(i => i.Id != id)).ToList())
        {
            _reported.TryRemove(gone, out _);
        }

        var ready = supervisor.Instances.Where(i => i.State == InstanceState.Ready && engines.Any(e => e.Id == i.EngineId)).ToList();
        var lists = await Task.WhenAll(ready.Select(async i => (i.EngineId, Models: await ReportedByAsync(i, ct))));
        var result = new Dictionary<(string, string), VideoModelInfo>();
        foreach (var (engineId, models) in lists)
        {
            foreach (var model in models)
            {
                result[(engineId, model.Id)] = model;
            }
        }

        return result;
    }

    private async Task<IReadOnlyList<VideoModelInfo>> ReportedByAsync(EngineInstance instance, CancellationToken ct)
    {
        if (_reported.TryGetValue(instance.Id, out var cached))
        {
            return cached;
        }

        try
        {
            using var channel = UdsChannelFactory.Create(instance.SocketPath);
            var reply = await new VideoGrpc.VideoClient(channel).ListModelsAsync(new ListVideoModelsRequest(), deadline: DateTime.UtcNow + ListDeadline, cancellationToken: ct);
            IReadOnlyList<VideoModelInfo> models = [.. reply.Models];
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
