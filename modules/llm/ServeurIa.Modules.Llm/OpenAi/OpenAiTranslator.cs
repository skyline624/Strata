using System.Text.Json;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.OpenAi;

/// <summary>OpenAI request bodies to the engine's <see cref="GenerateRequest"/>.</summary>
public sealed class OpenAiTranslator(ImageLoader images)
{
    public async Task<GenerateRequest> ToGenerateAsync(ChatRequest r, CancellationToken ct)
    {
        if (r.Messages is not { Count: > 0 })
        {
            throw LlmApiException.BadRequest("'messages' must be a non-empty array.", "messages");
        }

        if (r.N is > 1)
        {
            throw LlmApiException.BadRequest("Only n=1 is supported.", "n");
        }

        var request = new GenerateRequest
        {
            Model = r.Model ?? "",
            ToolChoice = ToToolChoice(r.ToolChoice),
            Sampling = ToSampling(r.Temperature, r.TopP, r.TopK, r.Seed, r.PresencePenalty, r.FrequencyPenalty),
            MaxTokens = ToMaxTokens(r.MaxCompletionTokens ?? r.MaxTokens),
            ReasoningEffort = ToReasoningEffort(r.ReasoningEffort),
        };
        request.Stop.AddRange(ToStop(r.Stop));
        foreach (var tool in r.Tools ?? [])
        {
            if (tool.Function?.Name is not { Length: > 0 } name)
            {
                throw LlmApiException.BadRequest("Every tool needs a function name.", "tools");
            }

            request.Tools.Add(new Tool
            {
                Name = name,
                Description = tool.Function.Description ?? "",
                ParametersJson = tool.Function.Parameters?.GetRawText() ?? "{}",
            });
        }

        foreach (var message in r.Messages)
        {
            request.Messages.Add(await ToMessageAsync(message, ct));
        }

        return request;
    }

    public static GenerateRequest ToGenerate(CompletionRequest r)
    {
        if (r.N is > 1)
        {
            throw LlmApiException.BadRequest("Only n=1 is supported.", "n");
        }

        var prompt = r.Prompt switch
        {
            { ValueKind: JsonValueKind.String } p => p.GetString(),
            { ValueKind: JsonValueKind.Array } p when p.GetArrayLength() == 1 && p[0].ValueKind == JsonValueKind.String => p[0].GetString(),
            _ => throw LlmApiException.BadRequest("'prompt' must be a string (or an array of one string).", "prompt"),
        };
        var request = new GenerateRequest
        {
            Model = r.Model ?? "",
            Sampling = ToSampling(r.Temperature, r.TopP, r.TopK, r.Seed, r.PresencePenalty, r.FrequencyPenalty),
            MaxTokens = ToMaxTokens(r.MaxTokens),
        };
        request.Stop.AddRange(ToStop(r.Stop));
        request.Messages.Add(new ChatMessage { Role = Role.User, Content = { new ContentPart { Text = prompt ?? "" } } });
        return request;
    }

    public static Sampling ToSampling(double? temperature, double? topP, int? topK, long? seed, double? presence, double? frequency)
    {
        var sampling = new Sampling();
        if (temperature is { } t)
        {
            sampling.Temperature = (float)t;
        }

        if (topP is { } p)
        {
            sampling.TopP = (float)p;
        }

        if (topK is { } k)
        {
            sampling.TopK = k;
        }

        if (seed is { } s)
        {
            sampling.Seed = (ulong)Math.Max(0, s);
        }

        if (presence is { } pp)
        {
            sampling.PresencePenalty = (float)pp;
        }

        if (frequency is { } fp)
        {
            sampling.FrequencyPenalty = (float)fp;
        }

        return sampling;
    }

    public static uint ToMaxTokens(int? value) => value switch
    {
        null => 0,
        > 0 => (uint)value,
        _ => throw LlmApiException.BadRequest("The token limit must be a positive integer.", "max_tokens"),
    };

    private async Task<ChatMessage> ToMessageAsync(ChatMessageDto m, CancellationToken ct)
    {
        var message = new ChatMessage
        {
            Role = m.Role switch
            {
                "system" or "developer" => Role.System,
                "user" => Role.User,
                "assistant" => Role.Assistant,
                "tool" => Role.Tool,
                _ => throw LlmApiException.BadRequest($"Unsupported message role '{m.Role}'.", "messages"),
            },
            ToolCallId = m.ToolCallId ?? "",
            Name = m.Name ?? "",
            Reasoning = m.ReasoningContent ?? "",
        };

        switch (m.Content)
        {
            case { ValueKind: JsonValueKind.String } text:
                if (text.GetString() is { Length: > 0 } s)
                {
                    message.Content.Add(new ContentPart { Text = s });
                }

                break;
            case { ValueKind: JsonValueKind.Array } parts:
                foreach (var part in parts.EnumerateArray())
                {
                    message.Content.Add(await ToPartAsync(part, ct));
                }

                break;
            case null or { ValueKind: JsonValueKind.Null }:
                break;
            default:
                throw LlmApiException.BadRequest("'content' must be a string or an array of parts.", "messages");
        }

        foreach (var call in m.ToolCalls ?? [])
        {
            message.ToolCalls.Add(new ToolCall
            {
                Id = call.Id ?? "",
                Name = call.Function?.Name ?? "",
                ArgumentsJson = call.Function?.Arguments is { Length: > 0 } args ? args : "{}",
            });
        }

        return message;
    }

    private async Task<ContentPart> ToPartAsync(JsonElement part, CancellationToken ct)
    {
        var type = part.ValueKind == JsonValueKind.Object && part.TryGetProperty("type", out var t) ? t.GetString() : null;
        switch (type)
        {
            case "text" when part.TryGetProperty("text", out var text) && text.ValueKind == JsonValueKind.String:
                return new ContentPart { Text = text.GetString()! };
            case "image_url" when part.TryGetProperty("image_url", out var image):
                var url = image.ValueKind == JsonValueKind.String
                    ? image.GetString()
                    : image.ValueKind == JsonValueKind.Object && image.TryGetProperty("url", out var u) ? u.GetString() : null;
                return !string.IsNullOrEmpty(url)
                    ? new ContentPart { Image = await images.LoadAsync(url, ct) }
                    : throw LlmApiException.BadRequest("'image_url' needs a url.", "messages");
            default:
                throw LlmApiException.BadRequest($"Unsupported content part type '{type}'.", "messages");
        }
    }

    private static string ToToolChoice(JsonElement? choice) => choice switch
    {
        null or { ValueKind: JsonValueKind.Null } => "",
        { ValueKind: JsonValueKind.String } s when s.GetString() is "auto" or "none" or "required" => s.GetString()!,
        { ValueKind: JsonValueKind.Object } o when o.TryGetProperty("function", out var f) && f.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String => n.GetString()!,
        _ => throw LlmApiException.BadRequest("Invalid 'tool_choice'.", "tool_choice"),
    };

    private static string ToReasoningEffort(string? effort) => effort switch
    {
        null or "" or "none" => "",
        "minimal" or "low" => "low",
        "medium" => "medium",
        "high" or "xhigh" => "high",
        _ => throw LlmApiException.BadRequest($"Unsupported reasoning_effort '{effort}'.", "reasoning_effort"),
    };

    private static IEnumerable<string> ToStop(JsonElement? stop) => stop switch
    {
        null or { ValueKind: JsonValueKind.Null } => [],
        { ValueKind: JsonValueKind.String } s => [s.GetString()!],
        { ValueKind: JsonValueKind.Array } a when a.EnumerateArray().All(x => x.ValueKind == JsonValueKind.String) => a.EnumerateArray().Select(x => x.GetString()!),
        _ => throw LlmApiException.BadRequest("'stop' must be a string or an array of strings.", "stop"),
    };
}
