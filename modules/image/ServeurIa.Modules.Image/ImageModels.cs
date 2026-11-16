using System.Collections.Concurrent;
using Grpc.Core;
using ServeurIa.Contracts.Image.V1;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Profiles;
using ServeurIa.Infrastructure.Engines;
using ImageGrpc = ServeurIa.Contracts.Image.V1.Image;

namespace ServeurIa.Modules.Image;

/// <summary>
/// An image model a caller can name. <see cref="State"/> and <see cref="LicenseAccepted"/> come from the model store
/// (null for a model it does not know); the rest comes from the engine and is null until a running engine has reported it.
/// </summary>
public sealed record ImageModel(
    string Id,
    string EngineId,
    string? State,
    bool? LicenseAccepted,
    bool? ImageToImage = null,
    bool? Loras = null,
    uint? MaxCount = null);

/// <summary>The route of a request: the manifest model the scheduler should load, on the engine that declares it.</summary>
public sealed record ImageRoute(string EngineId, string ModelId);

/// <summary>
/// Maps a model id to its engine: manifest models of the image engines the active profile allows, completed with what
/// running engines report (never starting one to ask).
/// </summary>
public sealed class ImageModels(IEngineCatalog catalog, IEngineSupervisor supervisor, IProfileService profiles, IModelStore store)
{
    public const string Module = "image";

    private static readonly TimeSpan ListDeadline = TimeSpan.FromSeconds(3);

    // What each running instance reported; instances are immutable once started, so one ask is enough.
    private readonly ConcurrentDictionary<Guid, IReadOnlyList<ImageModelInfo>> _reported = new();

    public async Task<IReadOnlyList<ImageModel>> ListAsync(CancellationToken ct)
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
                    return new ImageModel(
                        x.Model.Id,
                        x.Engine.Id,
                        known?.State.ToString(),
                        known?.LicenseAccepted,
                        info?.ImageToImage,
                        info?.Loras,
                        info?.MaxCount);
                })
                .OrderBy(m => m.Id, StringComparer.Ordinal),
        ];
    }

    /// <param name="model">The requested model; null picks the first one available.</param>
    public async Task<(ImageRoute Route, uint? MaxCount)> ResolveAsync(string? model, CancellationToken ct)
    {
        var all = await ListAsync(ct);
        var found = string.IsNullOrWhiteSpace(model)
            ? all.Count > 0 ? all[0] : throw new ImageException(503, "No image model is available.")
            : all.FirstOrDefault(m => m.Id == model) ?? throw new ImageException(404, $"Unknown image model '{model}'.");
        return (new ImageRoute(found.EngineId, found.Id), found.MaxCount);
    }

    private async Task<IReadOnlyList<EngineManifest>> AllowedEnginesAsync(CancellationToken ct)
    {
        if (await profiles.GetEnabledModulesAsync(ct) is { } enabled && !enabled.Contains(Module))
        {
            throw new ImageException(503, "The Image module is disabled.");
        }

        var profile = await profiles.GetActiveAsync(ct);
        return
        [
            .. catalog.All.Where(e => e.Module == Module
                && (e.Requirements.Gpus.Min == 0
                    || profile.AllowedEngines.Values.Any(v => v.Contains(Profile.Wildcard) || v.Contains(e.Id)))),
        ];
    }

    private async Task<Dictionary<(string EngineId, string ModelId), ImageModelInfo>> ReportedAsync(IReadOnlyList<EngineManifest> engines, CancellationToken ct)
    {
        foreach (var gone in _reported.Keys.Where(id => supervisor.Instances.All(i => i.Id != id)).ToList())
        {
            _reported.TryRemove(gone, out _);
        }

        var ready = supervisor.Instances.Where(i => i.State == InstanceState.Ready && engines.Any(e => e.Id == i.EngineId)).ToList();
        var lists = await Task.WhenAll(ready.Select(async i => (i.EngineId, Models: await ReportedByAsync(i, ct))));
        var result = new Dictionary<(string, string), ImageModelInfo>();
        foreach (var (engineId, models) in lists)
        {
            foreach (var model in models)
            {
                result[(engineId, model.Id)] = model;
            }
        }

        return result;
    }

    private async Task<IReadOnlyList<ImageModelInfo>> ReportedByAsync(EngineInstance instance, CancellationToken ct)
    {
        if (_reported.TryGetValue(instance.Id, out var cached))
        {
            return cached;
        }

        try
        {
            using var channel = UdsChannelFactory.Create(instance.SocketPath);
            var reply = await new ImageGrpc.ImageClient(channel).ListModelsAsync(new ListImageModelsRequest(), deadline: DateTime.UtcNow + ListDeadline, cancellationToken: ct);
            IReadOnlyList<ImageModelInfo> models = [.. reply.Models];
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
