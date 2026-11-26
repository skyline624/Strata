using System.Runtime.CompilerServices;
using Grpc.Core;
using Grpc.Net.Client;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Modules.Llm.Http;
using LlmGrpc = ServeurIa.Contracts.Llm.V1.Llm;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary>Everything a generation produced, once the stream is read to its end.</summary>
public sealed record Generation(
    string Text,
    string Reasoning,
    IReadOnlyList<GeneratedToolCall> ToolCalls,
    FinishReason Reason,
    Usage Usage);

public sealed record GeneratedToolCall(string Id, string Name, string ArgumentsJson);

/// <summary>
/// The right to talk to one engine for a while: it owns the scheduler lease, so disposing it (when the
/// answer is complete or the caller went away) lets the scheduler evict the engine.
/// </summary>
public sealed class LlmSession : IAsyncDisposable
{
    private readonly Lease _lease;
    private readonly GrpcChannel _channel;
    private readonly LlmGrpc.LlmClient _client;

    internal LlmSession(ModelRoute route, Lease lease)
    {
        Route = route;
        _lease = lease;
        _channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        _client = new LlmGrpc.LlmClient(_channel);
    }

    public ModelRoute Route { get; }

    /// <summary>The engine's chunks. Cancelling <paramref name="ct"/> (or leaving early) cancels the RPC, which stops generation.</summary>
    public async IAsyncEnumerable<GenerateChunk> GenerateAsync(GenerateRequest request, [EnumeratorCancellation] CancellationToken ct)
    {
        request.Model = Route.Model;
        using var call = _client.Generate(request, cancellationToken: ct);
        await foreach (var chunk in call.ResponseStream.ReadAllAsync(ct))
        {
            yield return chunk;
        }
    }

    public async Task<uint> CountTokensAsync(CountTokensRequest request, CancellationToken ct)
    {
        request.Model = Route.Model;
        return (await _client.CountTokensAsync(request, cancellationToken: ct)).Tokens;
    }

    /// <summary>Checks that a not-declared model is really served by the engine now running.</summary>
    internal async Task EnsureModelAsync(CancellationToken ct)
    {
        var reply = await _client.ListModelsAsync(new ListModelsRequest(), cancellationToken: ct);
        if (reply.Models.All(m => m.Id != Route.Model))
        {
            throw LlmApiException.ModelNotFound(Route.Model);
        }
    }

    public async ValueTask DisposeAsync()
    {
        _channel.Dispose();
        await _lease.DisposeAsync();
    }
}

public sealed class LlmGateway(IScheduler scheduler, ModelRouter router)
{
    /// <summary>Waits for an engine serving <paramref name="model"/> (starting it if needed) and returns the session that holds it.</summary>
    public Task<LlmSession> OpenAsync(string? model, Guid accountId, WorkPriority priority, CancellationToken ct) =>
        OpenAsync(model, accountId, priority, preferReady: false, ct);

    internal async Task<LlmSession> OpenAsync(string? model, Guid accountId, WorkPriority priority, bool preferReady, CancellationToken ct)
    {
        var ready = preferReady && string.IsNullOrWhiteSpace(model)
            ? await router.ResolveReadyAsync(scheduler.Snapshot.Instances, ct)
            : null;
        var route = ready ?? await router.ResolveAsync(model, ct);
        var lease = await scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), ModelRouter.Module, route.EngineId, route.ModelId, priority, accountId), ct);
        var session = new LlmSession(route, lease);
        try
        {
            if (route.Dynamic && route.Model.Length > 0)
            {
                await session.EnsureModelAsync(ct);
            }

            return session;
        }
        catch
        {
            await session.DisposeAsync();
            throw;
        }
    }

    public static async Task<Generation> CollectAsync(IAsyncEnumerable<GenerateChunk> chunks)
    {
        var text = new System.Text.StringBuilder();
        var reasoning = new System.Text.StringBuilder();
        var calls = new SortedDictionary<uint, (string Id, string Name, System.Text.StringBuilder Args)>();
        Finish? finish = null;
        await foreach (var chunk in chunks)
        {
            switch (chunk.ChunkCase)
            {
                case GenerateChunk.ChunkOneofCase.TextDelta:
                    text.Append(chunk.TextDelta);
                    break;
                case GenerateChunk.ChunkOneofCase.ReasoningDelta:
                    reasoning.Append(chunk.ReasoningDelta);
                    break;
                case GenerateChunk.ChunkOneofCase.ToolCall:
                    var delta = chunk.ToolCall;
                    var known = calls.TryGetValue(delta.Index, out var c) ? c : (Id: "", Name: "", Args: new System.Text.StringBuilder());
                    calls[delta.Index] = (delta.Id.Length > 0 ? delta.Id : known.Id, delta.Name.Length > 0 ? delta.Name : known.Name, known.Args.Append(delta.ArgumentsDelta));
                    break;
                case GenerateChunk.ChunkOneofCase.Finish:
                    finish = chunk.Finish;
                    break;
            }
        }

        var done = RequireFinish(finish);
        return new Generation(
            text.ToString(),
            reasoning.ToString(),
            [.. calls.Select(kv => new GeneratedToolCall(kv.Value.Id.Length > 0 ? kv.Value.Id : $"call_{kv.Key}", kv.Value.Name, kv.Value.Args.ToString()))],
            done.Reason,
            done.Usage ?? new Usage());
    }

    /// <summary>The engine's closing chunk, or the error to report when it ended badly or not at all.</summary>
    public static Finish RequireFinish(Finish? finish)
    {
        if (finish is null)
        {
            throw new LlmApiException(StatusCodes.Status502BadGateway, "The engine closed the stream before the end of the answer.");
        }

        return finish.Reason == FinishReason.Error
            ? throw new LlmApiException(StatusCodes.Status500InternalServerError, "The generation failed in the engine.")
            : finish;
    }
}
