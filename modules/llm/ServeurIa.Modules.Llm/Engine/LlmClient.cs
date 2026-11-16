using System.Runtime.CompilerServices;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary>
/// The LLM module for other modules (audio summaries…): same routing and scheduling as the HTTP API, no HTTP in between.
/// Scoped because the account-less overload reads the current request's account. The lease is Interactive: callers are
/// short requests somebody waits for, and the lease is released as soon as the answer is read.
/// </summary>
internal sealed class LlmClient(LlmGateway gateway, ICurrentAccount current) : ILlmClient
{
    public IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default) =>
        CompleteAsync(current.AccountId ?? Guid.Empty, model, messages, maxTokens, options, ct);

    public async IAsyncEnumerable<string> CompleteAsync(
        Guid accountId,
        string? model,
        IReadOnlyList<(string role, string text)> messages,
        int? maxTokens = null,
        LlmOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var request = new GenerateRequest { MaxTokens = (uint)(maxTokens ?? 0) };
        if (options?.Temperature is { } temperature)
        {
            request.Sampling = new Sampling { Temperature = temperature };
        }

        if (options?.Stop is { } stop)
        {
            request.Stop.AddRange(stop);
        }

        // "none" is what the engines read as "no thinking" (the contract lists low, medium and high; an empty value leaves the model's default).
        if (options?.ReasoningOff == true)
        {
            request.ReasoningEffort = "none";
        }

        // JSON mode is an instruction in the leading system message (a second system message breaks some chat templates).
        IReadOnlyList<(string role, string text)> turns = options?.Json == true
            ? messages.Count > 0 && messages[0].role == "system"
                ? [(messages[0].role, $"{messages[0].text}\n\n{LlmJson.Instruction}"), .. messages.Skip(1)]
                : [("system", LlmJson.Instruction), .. messages]
            : messages;
        foreach (var (role, text) in turns)
        {
            request.Messages.Add(Message(role, text));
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

    private static ChatMessage Message(string role, string text) => new()
    {
        Role = role switch
        {
            "system" => Role.System,
            "user" => Role.User,
            "assistant" => Role.Assistant,
            _ => throw new ArgumentException($"Unsupported role '{role}'.", nameof(role)),
        },
        Content = { new ContentPart { Text = text } },
    };
}
