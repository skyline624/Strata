using System.Text;
using System.Text.Json;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Llm.OpenAi;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>
/// Responses API bodies to the engine's <see cref="GenerateRequest"/>. The input items (messages, <c>function_call</c>, <c>function_call_output</c>,
/// <c>reasoning</c>) become the chat the engines know: a <c>function_call</c> joins the assistant message before it, a <c>reasoning</c> item
/// becomes the reasoning of the assistant message after it. Tools of another type than <c>function</c> (web search, local shell, freeform) are ignored: no engine runs them.
/// </summary>
public sealed class ResponsesTranslator(ImageLoader images)
{
    /// <param name="history">Items replayed from <c>previous_response_id</c>, before the request's own input.</param>
    /// <returns>The engine request, and every input item (history then input) for the store.</returns>
    public async Task<(GenerateRequest Request, IReadOnlyList<JsonElement> Items)> ToGenerateAsync(ResponsesRequest r, IReadOnlyList<JsonElement> history, CancellationToken ct)
    {
        try
        {
            return await TranslateAsync(r, history, ct);
        }
        catch (Exception e) when (e is KeyNotFoundException or InvalidOperationException)
        {
            // An item without its required field, or a field of the wrong JSON type.
            throw LlmApiException.BadRequest($"input: malformed item ({e.Message}).", "input");
        }
    }

    private async Task<(GenerateRequest, IReadOnlyList<JsonElement>)> TranslateAsync(ResponsesRequest r, IReadOnlyList<JsonElement> history, CancellationToken ct)
    {
        List<JsonElement> items = [.. history, .. InputItems(r.Input)];
        if (items.Count == 0)
        {
            throw LlmApiException.BadRequest("'input' is required.", "input");
        }

        var request = new GenerateRequest
        {
            Model = r.Model ?? "",
            ToolChoice = ToToolChoice(r.ToolChoice),
            Sampling = OpenAiTranslator.ToSampling(r.Temperature, r.TopP, null, null, null, null),
            MaxTokens = OpenAiTranslator.ToMaxTokens(r.MaxOutputTokens),
            ReasoningEffort = OpenAiTranslator.ToReasoningEffort(r.Reasoning?.Effort),
        };
        foreach (var tool in r.Tools ?? [])
        {
            if (Str(tool, "type") is not (null or "function"))
            {
                continue;
            }

            var function = tool.TryGetProperty("function", out var inner) && inner.ValueKind == JsonValueKind.Object ? inner : tool;
            request.Tools.Add(new Tool
            {
                Name = Str(function, "name") is { Length: > 0 } name ? name : throw LlmApiException.BadRequest("Every function tool needs a name.", "tools"),
                Description = Str(function, "description") ?? "",
                ParametersJson = function.TryGetProperty("parameters", out var parameters) && parameters.ValueKind == JsonValueKind.Object ? parameters.GetRawText() : "{}",
            });
        }

        // System and developer messages before the first turn join the system prompt (with `instructions`); later ones become user reminders, so the prompt prefix stays stable.
        var system = new List<string>();
        if (!string.IsNullOrEmpty(r.Instructions))
        {
            system.Add(r.Instructions);
        }

        var turns = new List<ChatMessage>();
        var reasoning = new StringBuilder();
        foreach (var item in items)
        {
            if (item.ValueKind != JsonValueKind.Object)
            {
                throw LlmApiException.BadRequest("Every input item must be an object.", "input");
            }

            switch (Str(item, "type") ?? (item.TryGetProperty("role", out _) ? "message" : null))
            {
                case "message":
                    var role = Str(item, "role");
                    if (role is "system" or "developer")
                    {
                        var text = string.Concat((await PartsAsync(item, ct)).Where(p => p.PartCase == ContentPart.PartOneofCase.Text).Select(p => p.Text));
                        if (turns.Count == 0 && text.Length > 0)
                        {
                            system.Add(text);
                        }
                        else if (text.Length > 0)
                        {
                            turns.Add(new ChatMessage { Role = Role.User, Content = { new ContentPart { Text = $"<system-reminder>\n{text}\n</system-reminder>" } } });
                        }

                        break;
                    }

                    var message = new ChatMessage
                    {
                        Role = role switch
                        {
                            "user" => Role.User,
                            "assistant" => Role.Assistant,
                            _ => throw LlmApiException.BadRequest($"Unsupported message role '{role}'.", "input"),
                        },
                    };
                    message.Content.AddRange(await PartsAsync(item, ct));
                    if (message.Role == Role.Assistant)
                    {
                        message.Reasoning = TakeReasoning(reasoning);
                    }

                    turns.Add(message);
                    break;
                case "function_call":
                    var call = new ToolCall
                    {
                        Id = Str(item, "call_id") ?? Str(item, "id") ?? "",
                        Name = Str(item, "name") is { Length: > 0 } called ? called : throw LlmApiException.BadRequest("A function_call item needs a name.", "input"),
                        ArgumentsJson = Str(item, "arguments") is { Length: > 0 } args ? args : "{}",
                    };
                    if (turns.Count > 0 && turns[^1].Role == Role.Assistant)
                    {
                        turns[^1].ToolCalls.Add(call);
                        turns[^1].Reasoning += TakeReasoning(reasoning);
                    }
                    else
                    {
                        turns.Add(new ChatMessage { Role = Role.Assistant, ToolCalls = { call }, Reasoning = TakeReasoning(reasoning) });
                    }

                    break;
                case "function_call_output":
                    var result = new ChatMessage
                    {
                        Role = Role.Tool,
                        ToolCallId = Str(item, "call_id") is { Length: > 0 } answered ? answered : throw LlmApiException.BadRequest("A function_call_output item needs a call_id.", "input"),
                    };
                    if (item.TryGetProperty("output", out var output))
                    {
                        result.Content.AddRange(output.ValueKind switch
                        {
                            JsonValueKind.String => [new ContentPart { Text = output.GetString()! }],
                            JsonValueKind.Array => await ToPartsAsync(output, ct),
                            JsonValueKind.Null => [],
                            _ => [new ContentPart { Text = output.GetRawText() }],
                        });
                    }

                    turns.Add(result);
                    break;
                case "reasoning":
                    reasoning.Append(ReasoningText(item));
                    break;
                default:
                    throw LlmApiException.BadRequest($"Unsupported input item type '{Str(item, "type")}'.", "input");
            }
        }

        if (system.Count > 0)
        {
            request.Messages.Add(new ChatMessage { Role = Role.System, Content = { new ContentPart { Text = string.Join("\n\n", system) } } });
        }

        request.Messages.AddRange(turns);
        return (request, items);
    }

    /// <summary>The input as items: a string is one user message.</summary>
    private static IEnumerable<JsonElement> InputItems(JsonElement? input) => input switch
    {
        null or { ValueKind: JsonValueKind.Null } => [],
        { ValueKind: JsonValueKind.String } s => [JsonSerializer.SerializeToElement(new { type = "message", role = "user", content = new[] { new { type = "input_text", text = s.GetString() } } })],
        { ValueKind: JsonValueKind.Array } a => a.EnumerateArray(),
        _ => throw LlmApiException.BadRequest("'input' must be a string or an array of items.", "input"),
    };

    private Task<List<ContentPart>> PartsAsync(JsonElement item, CancellationToken ct) =>
        item.TryGetProperty("content", out var content)
            ? content.ValueKind switch
            {
                JsonValueKind.String => Task.FromResult<List<ContentPart>>(content.GetString() is { Length: > 0 } s ? [new ContentPart { Text = s }] : []),
                JsonValueKind.Array => ToPartsAsync(content, ct),
                JsonValueKind.Null => Task.FromResult<List<ContentPart>>([]),
                _ => throw LlmApiException.BadRequest("'content' must be a string or an array of parts.", "input"),
            }
            : Task.FromResult<List<ContentPart>>([]);

    private async Task<List<ContentPart>> ToPartsAsync(JsonElement parts, CancellationToken ct)
    {
        var result = new List<ContentPart>();
        foreach (var part in parts.EnumerateArray())
        {
            switch (Str(part, "type"))
            {
                case "input_text" or "output_text" or "text":
                    result.Add(new ContentPart { Text = Str(part, "text") ?? "" });
                    break;
                case "refusal":
                    result.Add(new ContentPart { Text = Str(part, "refusal") ?? "" });
                    break;
                case "input_image":
                    // image_url is the URL itself (or a data URI); a file_id is a file of the OpenAI platform.
                    var url = part.TryGetProperty("image_url", out var image)
                        ? image.ValueKind == JsonValueKind.Object ? Str(image, "url") : image.GetString()
                        : null;
                    result.Add(!string.IsNullOrEmpty(url)
                        ? new ContentPart { Image = await images.LoadAsync(url, ct) }
                        : throw LlmApiException.BadRequest("'input_image' needs an image_url.", "input"));
                    break;
                default:
                    throw LlmApiException.BadRequest($"Unsupported content part type '{Str(part, "type")}'.", "input");
            }
        }

        return result;
    }

    /// <summary>The raw reasoning of a <c>reasoning</c> item (its content, else its summary).</summary>
    private static string ReasoningText(JsonElement item)
    {
        foreach (var field in new[] { "content", "summary" })
        {
            if (item.TryGetProperty(field, out var list) && list.ValueKind == JsonValueKind.Array
                && string.Concat(list.EnumerateArray().Select(p => Str(p, "text"))) is { Length: > 0 } text)
            {
                return text;
            }
        }

        return "";
    }

    private static string TakeReasoning(StringBuilder pending)
    {
        var text = pending.ToString();
        pending.Clear();
        return text;
    }

    private static string ToToolChoice(JsonElement? choice) => choice switch
    {
        null or { ValueKind: JsonValueKind.Null } => "",
        { ValueKind: JsonValueKind.String } s when s.GetString() is "auto" or "none" or "required" => s.GetString()!,
        { ValueKind: JsonValueKind.Object } o when Str(o, "type") == "function"
            && (Str(o, "name") ?? (o.TryGetProperty("function", out var f) ? Str(f, "name") : null)) is { Length: > 0 } name => name,
        _ => throw LlmApiException.BadRequest("Invalid 'tool_choice'.", "tool_choice"),
    };

    private static string? Str(JsonElement element, string name) =>
        element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
}
