using System.Text.Json;
using System.Text.Json.Nodes;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Engine;

namespace ServeurIa.Modules.Llm.Anthropic;

/// <summary>Builders of the JSON the Anthropic Messages API returns.</summary>
public static class AnthropicResponses
{
    public static string NewId() => "msg_" + Guid.NewGuid().ToString("N");

    public static string StopReason(FinishReason reason) => reason switch
    {
        FinishReason.Length => "max_tokens",
        FinishReason.ToolCalls => "tool_use",
        _ => "end_turn",
    };

    public static JsonObject Message(string id, string model, Generation g)
    {
        var content = new JsonArray();
        if (g.Reasoning.Length > 0)
        {
            content.Add(new JsonObject { ["type"] = "thinking", ["thinking"] = g.Reasoning, ["signature"] = "" });
        }

        if (g.Text.Length > 0 || g.ToolCalls.Count == 0)
        {
            content.Add(new JsonObject { ["type"] = "text", ["text"] = g.Text });
        }

        foreach (var call in g.ToolCalls)
        {
            content.Add(new JsonObject { ["type"] = "tool_use", ["id"] = call.Id, ["name"] = call.Name, ["input"] = Input(call.ArgumentsJson) });
        }

        return new JsonObject
        {
            ["id"] = id,
            ["type"] = "message",
            ["role"] = "assistant",
            ["model"] = model,
            ["content"] = content,
            ["stop_reason"] = StopReason(g.Reason),
            ["stop_sequence"] = null,
            ["usage"] = new JsonObject { ["input_tokens"] = g.Usage.PromptTokens, ["output_tokens"] = g.Usage.CompletionTokens },
        };
    }

    /// <summary>
    /// The engine only knows the prompt size once it has finished, so the opening event reports 0 input tokens and
    /// <see cref="MessageDelta"/> carries the real count.
    /// </summary>
    public static JsonObject MessageStart(string id, string model) => new()
    {
        ["type"] = "message_start",
        ["message"] = new JsonObject
        {
            ["id"] = id,
            ["type"] = "message",
            ["role"] = "assistant",
            ["model"] = model,
            ["content"] = new JsonArray(),
            ["stop_reason"] = null,
            ["stop_sequence"] = null,
            ["usage"] = new JsonObject { ["input_tokens"] = 0, ["output_tokens"] = 0 },
        },
    };

    public static JsonObject BlockStart(int index, JsonObject block) => new() { ["type"] = "content_block_start", ["index"] = index, ["content_block"] = block };

    public static JsonObject BlockDelta(int index, JsonObject delta) => new() { ["type"] = "content_block_delta", ["index"] = index, ["delta"] = delta };

    public static JsonObject BlockStop(int index) => new() { ["type"] = "content_block_stop", ["index"] = index };

    public static JsonObject MessageDelta(FinishReason reason, Usage usage) => new()
    {
        ["type"] = "message_delta",
        ["delta"] = new JsonObject { ["stop_reason"] = StopReason(reason), ["stop_sequence"] = null },
        ["usage"] = new JsonObject { ["input_tokens"] = usage.PromptTokens, ["output_tokens"] = usage.CompletionTokens },
    };

    public static JsonObject ModelList(IReadOnlyList<PublicModel> models) => new()
    {
        ["data"] = new JsonArray([.. models.Select(m => (JsonNode)Model(m))]),
        ["has_more"] = false,
        ["first_id"] = models.Count > 0 ? models[0].Id : null,
        ["last_id"] = models.Count > 0 ? models[^1].Id : null,
    };

    public static JsonObject Model(PublicModel m) => new()
    {
        ["type"] = "model",
        ["id"] = m.Id,
        ["display_name"] = m.Id,
        ["created_at"] = "1970-01-01T00:00:00Z",
    };

    /// <summary>Tool arguments as an object; an engine that produced malformed JSON yields an empty input rather than a broken response.</summary>
    private static JsonObject Input(string argumentsJson)
    {
        try
        {
            return JsonNode.Parse(argumentsJson) is JsonObject o ? o : new JsonObject();
        }
        catch (JsonException)
        {
            return new JsonObject();
        }
    }
}
