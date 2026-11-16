using System.Text;
using System.Text.Json;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Llm.OpenAi;

namespace ServeurIa.Modules.Llm.Anthropic;

/// <summary>Anthropic Messages bodies to the engine's <see cref="GenerateRequest"/>.</summary>
public sealed class AnthropicTranslator(ImageLoader images)
{
    /// <param name="requireMaxTokens">true for <c>/v1/messages</c>; token counting has no limit to set.</param>
    public async Task<GenerateRequest> ToGenerateAsync(MessagesRequest r, bool requireMaxTokens, CancellationToken ct)
    {
        try
        {
            return await TranslateAsync(r, requireMaxTokens, ct);
        }
        catch (Exception e) when (e is KeyNotFoundException or InvalidOperationException)
        {
            // A block without its required field, or a field of the wrong JSON type.
            throw LlmApiException.BadRequest($"messages: malformed content ({e.Message}).");
        }
    }

    private async Task<GenerateRequest> TranslateAsync(MessagesRequest r, bool requireMaxTokens, CancellationToken ct)
    {
        if (r.Messages is not { Count: > 0 })
        {
            throw LlmApiException.BadRequest("messages: at least one message is required.");
        }

        if (requireMaxTokens && r.MaxTokens is not > 0)
        {
            throw LlmApiException.BadRequest("max_tokens: field required, and greater than 0.");
        }

        var request = new GenerateRequest
        {
            Model = r.Model ?? "",
            ToolChoice = ToToolChoice(r.ToolChoice),
            Sampling = OpenAiTranslator.ToSampling(r.Temperature, r.TopP, r.TopK, null, null, null),
            MaxTokens = r.MaxTokens is > 0 ? (uint)r.MaxTokens : 0,
            ReasoningEffort = ToReasoningEffort(r.OutputConfig, r.Thinking),
        };
        request.Stop.AddRange(r.StopSequences ?? []);
        foreach (var tool in r.Tools?.Where(t => t.InputSchema is not null) ?? [])
        {
            request.Tools.Add(new Tool { Name = tool.Name ?? "", Description = tool.Description ?? "", ParametersJson = tool.InputSchema!.Value.GetRawText() });
        }

        // System messages before the first turn join the system prompt; later ones become user reminders so the prompt prefix (and the engines' KV cache) stays stable.
        var system = new List<string>();
        if (ToSystemText(r.System) is { Length: > 0 } top)
        {
            system.Add(top);
        }

        var started = false;
        var turns = new List<ChatMessage>();
        foreach (var message in r.Messages)
        {
            if (message.Role == "system")
            {
                var text = ToSystemText(message.Content);
                if (!started)
                {
                    if (text.Length > 0)
                    {
                        system.Add(text);
                    }
                }
                else if (text.Length > 0)
                {
                    turns.Add(new ChatMessage { Role = Role.User, Content = { new ContentPart { Text = $"<system-reminder>\n{text}\n</system-reminder>" } } });
                }

                continue;
            }

            started = true;
            turns.AddRange(await ToMessagesAsync(message, ct));
        }

        if (system.Count > 0)
        {
            request.Messages.Add(new ChatMessage { Role = Role.System, Content = { new ContentPart { Text = string.Join("\n\n", system) } } });
        }

        request.Messages.AddRange(turns);

        return request;
    }

    private async Task<List<ChatMessage>> ToMessagesAsync(AnthropicMessageDto m, CancellationToken ct)
    {
        var assistant = m.Role switch
        {
            "assistant" => true,
            "user" => false,
            _ => throw LlmApiException.BadRequest($"messages: role must be 'user' or 'assistant', not '{m.Role}'."),
        };
        var main = new ChatMessage { Role = assistant ? Role.Assistant : Role.User };
        var results = new List<ChatMessage>();
        var reasoning = new StringBuilder();

        switch (m.Content)
        {
            case { ValueKind: JsonValueKind.String } text:
                main.Content.Add(new ContentPart { Text = text.GetString()! });
                break;
            case { ValueKind: JsonValueKind.Array } blocks:
                foreach (var block in blocks.EnumerateArray())
                {
                    switch (Type(block))
                    {
                        case "text":
                            main.Content.Add(new ContentPart { Text = block.GetProperty("text").GetString() ?? "" });
                            break;
                        case "image":
                            main.Content.Add(new ContentPart { Image = await ToImageAsync(block, ct) });
                            break;
                        case "thinking":
                            reasoning.Append(block.TryGetProperty("thinking", out var thought) ? thought.GetString() : "");
                            break;
                        case "redacted_thinking":
                            break;
                        case "tool_use" when assistant:
                            main.ToolCalls.Add(new ToolCall
                            {
                                Id = block.GetProperty("id").GetString() ?? "",
                                Name = block.GetProperty("name").GetString() ?? "",
                                ArgumentsJson = block.TryGetProperty("input", out var input) ? input.GetRawText() : "{}",
                            });
                            break;
                        case "tool_result" when !assistant:
                            results.Add(await ToToolResultAsync(block, ct));
                            break;
                        default:
                            throw LlmApiException.BadRequest($"messages: unsupported content block '{Type(block)}' in a {m.Role} message.");
                    }
                }

                break;
            default:
                throw LlmApiException.BadRequest("messages: content must be a string or an array of content blocks.");
        }

        main.Reasoning = reasoning.ToString();
        // The results of tool calls come first: they answer the assistant message just before.
        if (main.Content.Count > 0 || main.ToolCalls.Count > 0 || main.Reasoning.Length > 0)
        {
            results.Add(main);
        }

        return results;
    }

    private async Task<ChatMessage> ToToolResultAsync(JsonElement block, CancellationToken ct)
    {
        var message = new ChatMessage { Role = Role.Tool, ToolCallId = block.GetProperty("tool_use_id").GetString() ?? "" };
        if (!block.TryGetProperty("content", out var content))
        {
            return message;
        }

        switch (content.ValueKind)
        {
            case JsonValueKind.String:
                message.Content.Add(new ContentPart { Text = content.GetString()! });
                break;
            case JsonValueKind.Array:
                foreach (var part in content.EnumerateArray())
                {
                    message.Content.Add(Type(part) switch
                    {
                        "text" => new ContentPart { Text = part.GetProperty("text").GetString() ?? "" },
                        "image" => new ContentPart { Image = await ToImageAsync(part, ct) },
                        var other => throw LlmApiException.BadRequest($"messages: unsupported block '{other}' in a tool_result."),
                    });
                }

                break;
        }

        return message;
    }

    private async Task<Image> ToImageAsync(JsonElement block, CancellationToken ct)
    {
        if (!block.TryGetProperty("source", out var source))
        {
            throw LlmApiException.BadRequest("messages: an image block needs a source.");
        }

        return Type(source) switch
        {
            "base64" => ImageLoader.FromBase64(source.GetProperty("media_type").GetString() ?? "", source.GetProperty("data").GetString() ?? ""),
            "url" => await images.LoadAsync(source.GetProperty("url").GetString() ?? "", ct),
            var other => throw LlmApiException.BadRequest($"messages: unsupported image source '{other}'."),
        };
    }

    private static string? Type(JsonElement element) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty("type", out var type) ? type.GetString() : null;

    private static string ToSystemText(JsonElement? system) => system switch
    {
        null or { ValueKind: JsonValueKind.Null } => "",
        { ValueKind: JsonValueKind.String } s => s.GetString()!,
        { ValueKind: JsonValueKind.Array } a => string.Join("\n\n", a.EnumerateArray().Where(b => Type(b) == "text").Select(b => b.GetProperty("text").GetString())),
        _ => throw LlmApiException.BadRequest("system: must be a string or an array of text blocks."),
    };

    private static string ToToolChoice(JsonElement? choice)
    {
        if (choice is not { ValueKind: JsonValueKind.Object } o)
        {
            return "";
        }

        return Type(o) switch
        {
            "auto" => "auto",
            "any" => "required",
            "none" => "none",
            "tool" when o.TryGetProperty("name", out var name) && name.GetString() is { Length: > 0 } n => n,
            _ => throw LlmApiException.BadRequest("tool_choice: invalid value."),
        };
    }

    /// <summary>An explicit effort wins, else the thinking budget picks a coarse effort: the engines only know low, medium and high. "disabled" stays "" (the OpenAI path maps "none" to "" too).</summary>
    private static string ToReasoningEffort(OutputConfigDto? output, ThinkingDto? thinking) => (output?.Effort, thinking) switch
    {
        ("low", _) => "low",
        ("medium", _) => "medium",
        ("high" or "xhigh" or "max", _) => "high",
        (_, { Type: "enabled", BudgetTokens: <= 2048 }) => "low",
        (_, { Type: "enabled", BudgetTokens: <= 8192 }) => "medium",
        (_, { Type: "enabled" }) => "high",
        (_, { Type: "adaptive" }) => "medium",
        _ => "",
    };
}
