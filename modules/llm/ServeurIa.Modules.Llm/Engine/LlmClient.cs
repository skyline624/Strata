using System.Runtime.CompilerServices;
using Google.Protobuf;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Scheduling;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.Engine;

/// <summary>
/// The LLM module for other modules (audio summaries…): same routing and scheduling as the HTTP API, no HTTP in between.
/// Scoped because the account-less overload reads the current request's account. The lease is Interactive: callers are
/// short requests somebody waits for, and the lease is released as soon as the answer is read.
/// </summary>
internal sealed class LlmClient(LlmGateway gateway, ModelRouter router, ICurrentAccount current) : ILlmClient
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
        var request = Build(messages, maxTokens, options);
        await using var session = await gateway.OpenAsync(model, accountId, WorkPriority.Interactive, options?.PreferReadyModel == true, ct);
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

    public async Task<LlmReply> ChatAsync(
        Guid accountId,
        string? model,
        IReadOnlyList<LlmMessage> messages,
        IReadOnlyList<LlmTool> tools,
        string? toolChoice = null,
        int? maxTokens = null,
        LlmOptions? options = null,
        CancellationToken ct = default)
    {
        var request = Build([], maxTokens, options is null ? null : options with { Json = false });
        if (model is null && messages.Any(m => m.Images is { Count: > 0 }))
        {
            try
            {
                model = await router.VisionModelAsync(ct);
            }
            catch (LlmApiException e)
            {
                throw new LlmUnavailableException(e.Message);
            }
        }

        // JSON mode: the instruction goes to the leading system message, like in CompleteAsync.
        var turns = options?.Json == true
            ? messages.Count > 0 && messages[0].Role == "system"
                ? [messages[0] with { Text = $"{messages[0].Text}\n\n{LlmJson.Instruction}" }, .. messages.Skip(1)]
                : [new LlmMessage("system", LlmJson.Instruction), .. messages]
            : messages;
        foreach (var turn in turns)
        {
            var message = Message(turn.Role, turn.Text);
            foreach (var image in turn.Images ?? [])
            {
                message.Content.Add(new ContentPart { Image = new Image { Data = ByteString.CopyFrom(image.Data), MimeType = image.MimeType } });
            }

            message.ToolCallId = turn.ToolCallId ?? "";
            foreach (var call in turn.ToolCalls ?? [])
            {
                message.ToolCalls.Add(new ToolCall { Id = call.Id, Name = call.Name, ArgumentsJson = call.ArgumentsJson });
            }

            request.Messages.Add(message);
        }

        foreach (var tool in tools)
        {
            request.Tools.Add(new Tool { Name = tool.Name, Description = tool.Description, ParametersJson = tool.ParametersJson });
        }

        if (tools.Count > 0 && toolChoice is { Length: > 0 })
        {
            request.ToolChoice = toolChoice;
        }

        await using var session = await gateway.OpenAsync(model, accountId, WorkPriority.Interactive, options?.PreferReadyModel == true, ct);
        var generation = await LlmGateway.CollectAsync(session.GenerateAsync(request, ct));
        return new LlmReply(
            generation.Text,
            [.. generation.ToolCalls.Select(c => new LlmToolCall(c.Id, c.Name, c.ArgumentsJson))],
            generation.Reason switch
            {
                FinishReason.ToolCalls => "tool_calls",
                FinishReason.Length => "length",
                _ => "stop",
            });
    }


    /// <summary>The request for a plain chat: sampling, stop, reasoning, and the turns (JSON mode adds its instruction to the leading system message).</summary>
    private static GenerateRequest Build(IReadOnlyList<(string role, string text)> messages, int? maxTokens, LlmOptions? options)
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

        return request;
    }

    private static ChatMessage Message(string role, string text) => new()
    {
        Role = role switch
        {
            "system" => Role.System,
            "user" => Role.User,
            "assistant" => Role.Assistant,
            "tool" => Role.Tool,
            _ => throw new ArgumentException($"Unsupported role '{role}'.", nameof(role)),
        },
        Content = { new ContentPart { Text = text } },
    };
}
