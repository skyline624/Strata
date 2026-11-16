using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary><paramref name="Role"/> is <c>system</c>, <c>user</c> or <c>assistant</c>.</summary>
public sealed record LlmMessage(string Role, string Content);

public sealed record LlmCompletion(string Text, string Reasoning, int PromptTokens, int CompletionTokens);

/// <summary>The LLM module for other modules (summaries, MCP): same routing and scheduling as the HTTP API, no HTTP in between.</summary>
public interface ILlmClient
{
    /// <param name="model">null picks the first available model.</param>
    /// <param name="priority"><see cref="WorkPriority.Batch"/> for work nobody is waiting on.</param>
    Task<LlmCompletion> CompleteAsync(
        Guid accountId,
        IReadOnlyList<LlmMessage> messages,
        string? model = null,
        int? maxTokens = null,
        WorkPriority priority = WorkPriority.Interactive,
        CancellationToken ct = default);
}

internal sealed class LlmClient(LlmGateway gateway) : ILlmClient
{
    public async Task<LlmCompletion> CompleteAsync(
        Guid accountId,
        IReadOnlyList<LlmMessage> messages,
        string? model,
        int? maxTokens,
        WorkPriority priority,
        CancellationToken ct)
    {
        var request = new GenerateRequest { MaxTokens = (uint)Math.Max(0, maxTokens ?? 0) };
        foreach (var message in messages)
        {
            request.Messages.Add(new ChatMessage
            {
                Role = message.Role switch
                {
                    "system" => Role.System,
                    "user" => Role.User,
                    "assistant" => Role.Assistant,
                    _ => throw new ArgumentException($"Unsupported role '{message.Role}'.", nameof(messages)),
                },
                Content = { new ContentPart { Text = message.Content } },
            });
        }

        await using var session = await gateway.OpenAsync(model, accountId, priority, ct);
        var result = await LlmGateway.CollectAsync(session.GenerateAsync(request, ct));
        return new LlmCompletion(result.Text, result.Reasoning, (int)result.Usage.PromptTokens, (int)result.Usage.CompletionTokens);
    }
}
