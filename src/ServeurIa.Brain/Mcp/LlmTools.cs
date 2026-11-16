#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using Microsoft.AspNetCore.Authorization;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Modules.Llm.Engine;

namespace ServeurIa.Brain.Mcp;

public sealed record ChatTurn(
    [property: Description("One of 'system', 'user' or 'assistant'.")] string Role,
    [property: Description("The text of the message.")] string Content);

public sealed record ModelList([property: Description("Models the server can run now or start on demand.")] IReadOnlyList<PublicModel> Models);

/// <summary>Language models. Same routing and scheduling as the <c>/v1</c> API.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Llm)]
public sealed class LlmTools(ILlmClient llm, ModelRouter router)
{
    private const int MaxTokensLimit = 32768;

    [McpServerTool(Name = "chat", Title = "Chat", Destructive = false, OpenWorld = false)]
    [Description("Ask a language model hosted on this server and get its answer as text. Give either 'prompt' (one user message) or 'messages' (a conversation). The server waits for a free GPU and starts the model if needed, so the first call can take a while.")]
    public Task<string> Chat(
        [Description("Model id, as listed by list_models. Omit to let the server choose any available language model.")] string? model = null,
        [Description("A single user message. Ignored when 'messages' is given.")] string? prompt = null,
        [Description("The conversation so far, oldest first. Roles: system, user, assistant.")] ChatTurn[]? messages = null,
        [Description("Upper bound on the generated tokens, 1 to 32768. Omit for the model default.")][Range(1, MaxTokensLimit)] int? max_tokens = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var turns = messages is { Length: > 0 }
                ? messages.Select(m => (role: m.Role.Trim().ToLowerInvariant(), text: m.Content)).ToList()
                : !string.IsNullOrWhiteSpace(prompt) ? [("user", prompt)] : throw new McpException("Give either 'prompt' or a non-empty 'messages'.");
            if (turns.Any(t => t.role is not ("system" or "user" or "assistant")))
            {
                throw new McpException("Message roles must be 'system', 'user' or 'assistant'.");
            }

            if (max_tokens is < 1 or > MaxTokensLimit)
            {
                throw new McpException($"'max_tokens' must be between 1 and {MaxTokensLimit}.");
            }

            var text = new System.Text.StringBuilder();
            await foreach (var delta in llm.CompleteAsync(model, turns, max_tokens, ct: ct))
            {
                text.Append(delta);
            }

            return text.ToString();
        });

    [McpServerTool(Name = "list_models", Title = "List models", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the language models this server can run, with their capabilities (context length, vision, tools, reasoning) when known.")]
    public Task<ModelList> ListModels(CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => new ModelList(await router.ListAsync(ct)));
}
