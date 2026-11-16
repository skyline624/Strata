using System.Runtime.CompilerServices;
using Grpc.Core;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;
using LlmGrpc = ServeurIa.Contracts.Llm.V1.Llm;

namespace ServeurIa.Modules.Audio;

/// <summary><see cref="ILlmClient"/> that goes through the scheduler and the engine's gRPC contract, with no HTTP hop.</summary>
public sealed class SchedulerLlmClient(IScheduler scheduler, ICurrentAccount current) : ILlmClient
{
    public IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, CancellationToken ct = default) =>
        CompleteAsync(current.AccountId ?? Guid.Empty, model, messages, ct);

    public async IAsyncEnumerable<string> CompleteAsync(
        Guid accountId,
        string? model,
        IReadOnlyList<(string role, string text)> messages,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var request = new GenerateRequest { Model = model ?? "" };
        foreach (var (role, text) in messages)
        {
            var message = new ChatMessage { Role = ToRole(role) };
            message.Content.Add(new ContentPart { Text = text });
            request.Messages.Add(message);
        }

        await using var lease = await scheduler.AcquireAsync(
            new WorkRequest(Guid.NewGuid(), "llm", null, string.IsNullOrEmpty(model) ? null : model, WorkPriority.Interactive, accountId),
            ct);
        using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
        using var call = new LlmGrpc.LlmClient(channel).Generate(request, cancellationToken: ct);
        await foreach (var chunk in call.ResponseStream.ReadAllAsync(ct))
        {
            switch (chunk.ChunkCase)
            {
                case GenerateChunk.ChunkOneofCase.TextDelta:
                    yield return chunk.TextDelta;
                    break;
                case GenerateChunk.ChunkOneofCase.Finish when chunk.Finish.Reason == FinishReason.Error:
                    throw new InvalidOperationException("The language model failed while generating.");
            }
        }
    }

    private static Role ToRole(string role) => role switch
    {
        "system" => Role.System,
        "assistant" => Role.Assistant,
        _ => Role.User,
    };
}
