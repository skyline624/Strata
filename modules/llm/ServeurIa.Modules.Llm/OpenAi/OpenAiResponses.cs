using System.Text.Json.Nodes;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Modules.Llm.Engine;

namespace ServeurIa.Modules.Llm.OpenAi;

/// <summary>Builders of the JSON the OpenAI API returns (objects are built fresh each time: a node has one parent).</summary>
public static class OpenAiResponses
{
    public static string NewId(string prefix) => prefix + "-" + Guid.NewGuid().ToString("N");

    public static string FinishName(FinishReason reason) => reason switch
    {
        FinishReason.Length => "length",
        FinishReason.ToolCalls => "tool_calls",
        _ => "stop",
    };

    public static JsonObject Usage(Usage usage) => new()
    {
        ["prompt_tokens"] = usage.PromptTokens,
        ["completion_tokens"] = usage.CompletionTokens,
        ["total_tokens"] = usage.PromptTokens + usage.CompletionTokens,
    };

    public static JsonObject Chat(string id, long created, string model, Generation g)
    {
        var message = new JsonObject
        {
            ["role"] = "assistant",
            ["content"] = g.Text.Length == 0 && g.ToolCalls.Count > 0 ? null : g.Text,
        };
        if (g.Reasoning.Length > 0)
        {
            message["reasoning_content"] = g.Reasoning;
        }

        if (g.ToolCalls.Count > 0)
        {
            message["tool_calls"] = new JsonArray([.. g.ToolCalls.Select(c => (JsonNode)new JsonObject
            {
                ["id"] = c.Id,
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.ArgumentsJson },
            })]);
        }

        return new JsonObject
        {
            ["id"] = id,
            ["object"] = "chat.completion",
            ["created"] = created,
            ["model"] = model,
            ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["message"] = message, ["finish_reason"] = FinishName(g.Reason) }),
            ["usage"] = Usage(g.Usage),
        };
    }

    public static JsonObject ChatChunk(string id, long created, string model, JsonObject delta, string? finishReason) => new()
    {
        ["id"] = id,
        ["object"] = "chat.completion.chunk",
        ["created"] = created,
        ["model"] = model,
        ["choices"] = new JsonArray(new JsonObject { ["index"] = 0, ["delta"] = delta, ["finish_reason"] = finishReason }),
    };

    /// <summary>The closing chunk of <c>stream_options.include_usage</c>: no choices, only usage.</summary>
    public static JsonObject UsageChunk(string id, long created, string model, Usage usage) => new()
    {
        ["id"] = id,
        ["object"] = "chat.completion.chunk",
        ["created"] = created,
        ["model"] = model,
        ["choices"] = new JsonArray(),
        ["usage"] = Usage(usage),
    };

    public static JsonObject ToolCallDelta(ToolCallDelta d)
    {
        var function = new JsonObject();
        if (d.Name.Length > 0)
        {
            function["name"] = d.Name;
        }

        function["arguments"] = d.ArgumentsDelta;
        var call = new JsonObject { ["index"] = d.Index };
        if (d.Id.Length > 0)
        {
            call["id"] = d.Id;
            call["type"] = "function";
        }

        call["function"] = function;
        return new JsonObject { ["tool_calls"] = new JsonArray(call) };
    }

    public static JsonObject Completion(string id, long created, string model, string text, string? finishReason, Usage? usage)
    {
        var body = new JsonObject
        {
            ["id"] = id,
            ["object"] = "text_completion",
            ["created"] = created,
            ["model"] = model,
            ["choices"] = new JsonArray(new JsonObject { ["text"] = text, ["index"] = 0, ["logprobs"] = null, ["finish_reason"] = finishReason }),
        };
        if (usage is not null)
        {
            body["usage"] = Usage(usage);
        }

        return body;
    }

    public static JsonObject ModelList(IEnumerable<PublicModel> models) => new()
    {
        ["object"] = "list",
        ["data"] = new JsonArray([.. models.Select(m => (JsonNode)Model(m))]),
    };

    public static JsonObject Model(PublicModel m)
    {
        var body = new JsonObject { ["id"] = m.Id, ["object"] = "model", ["created"] = 0, ["owned_by"] = m.EngineId };
        if (m.ContextLength is { } length and > 0)
        {
            body["context_length"] = length;
        }

        if (m.Vision is { } vision)
        {
            body["vision"] = vision;
        }

        if (m.Tools is { } tools)
        {
            body["tools"] = tools;
        }

        if (m.Reasoning is { } reasoning)
        {
            body["reasoning"] = reasoning;
        }

        return body;
    }
}
