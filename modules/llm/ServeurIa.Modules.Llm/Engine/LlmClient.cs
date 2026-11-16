using System.Runtime.CompilerServices;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary>
/// The LLM module for other modules (audio summaries…): same routing and scheduling as the HTTP API, no HTTP in between.
/// Scoped because the account-less overload reads the current request's account.
/// </summary>
internal sealed class LlmClient(LlmGateway gateway, ICurrentAccount current) : ILlmClient
{
    public IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, CancellationToken ct = default) =>
        CompleteAsync(current.AccountId ?? Guid.Empty, model, messages, maxTokens, ct);

    public async IAsyncEnumerable<string> CompleteAsync(
        Guid accountId,
        string? model,
        IReadOnlyList<(string role, string text)> messages,
        int? maxTokens = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var request = new GenerateRequest { MaxTokens = (uint)(maxTokens ?? 0) };
        foreach (var (role, text) in messages)
        {
            request.Messages.Add(new ChatMessage
            {
                Role = role switch
                {
                    "system" => Role.System,
                    "user" => Role.User,
                    "assistant" => Role.Assistant,
                    _ => throw new ArgumentException($"Unsupported role '{role}'.", nameof(messages)),
                },
                Content = { new ContentPart { Text = text } },
            });
        }

        await using var session = await gateway.OpenAsync(model, accountId, WorkPriority.Interactive, ct);
        Finish? finish = null;
        await foreach (var chunk in session.GenerateAsync(request, ct))
        {
            switch (chunk.ChunkCase)
            {
                case GenerateChunk.ChunkOneofCase.TextDelta:
                    yield return chunk.TextDelta;
                    break;
                case GenerateChunk.ChunkOneofCase.Finish:
                    finish = chunk.Finish;
                    break;
            }
        }

        LlmGateway.RequireFinish(finish);
    }
}
