using System.Text;
using System.Text.Json.Nodes;
using ServeurIa.Contracts.Llm.V1;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>
/// One generation told as a Responses API response: it turns the engine's chunks into the events of the stream
/// (<c>response.created</c> ... <c>response.completed</c>) and, in the same pass, into the final response object.
/// One output item is open at a time: a change of kind (reasoning, message, function call) or of tool-call index closes it and opens the next.
/// </summary>
public sealed class ResponseRun
{
    private enum Kind
    {
        Reasoning,
        Message,
        Call,
    }

    private sealed class OpenItem(Kind kind, string id, int index, string key)
    {
        public Kind Kind { get; } = kind;

        public string Id { get; } = id;

        public int Index { get; } = index;

        /// <summary>"reasoning", "message" or "call:{tool index}".</summary>
        public string Key { get; } = key;

        public StringBuilder Text { get; } = new();

        public string CallId { get; set; } = "";

        public string Name { get; set; } = "";
    }

    private readonly JsonObject _echo;
    private readonly JsonArray _output = [];
    private OpenItem? _open;
    private int _sequence;

    /// <param name="echo">The request fields the response repeats (instructions, tools, temperature...).</param>
    public ResponseRun(string id, string model, long createdAt, JsonObject echo)
    {
        Id = id;
        Model = model;
        CreatedAt = createdAt;
        _echo = echo;
    }

    public string Id { get; }

    public string Model { get; }

    public long CreatedAt { get; }

    /// <summary>The response as it ended; null while the run goes on.</summary>
    public JsonObject? Final { get; private set; }

    /// <summary>The finished output items (what a later request replays).</summary>
    public IEnumerable<JsonNode> OutputItems => _output.Where(n => n is not null).Select(n => n!.DeepClone());

    public static string NewId(string prefix) => prefix + "_" + Guid.NewGuid().ToString("N");

    /// <summary>The response while it runs, with nothing yet in its output.</summary>
    public JsonObject Snapshot(string status = "in_progress") => Build(status, [], null, null, null);

    public IReadOnlyList<JsonObject> Start() => [Event("response.created", e => e["response"] = Snapshot()), Event("response.in_progress", e => e["response"] = Snapshot())];

    public IReadOnlyList<JsonObject> Accept(GenerateChunk chunk)
    {
        var events = new List<JsonObject>();
        switch (chunk.ChunkCase)
        {
            case GenerateChunk.ChunkOneofCase.ReasoningDelta:
                var thought = Ensure(events, Kind.Reasoning, "reasoning");
                thought.Text.Append(chunk.ReasoningDelta);
                events.Add(Event("response.reasoning_text.delta", e => Fill(e, thought, delta: chunk.ReasoningDelta)));
                break;
            case GenerateChunk.ChunkOneofCase.TextDelta:
                var message = Ensure(events, Kind.Message, "message");
                message.Text.Append(chunk.TextDelta);
                events.Add(Event("response.output_text.delta", e =>
                {
                    Fill(e, message, delta: chunk.TextDelta);
                    e["logprobs"] = new JsonArray();
                }));
                break;
            case GenerateChunk.ChunkOneofCase.ToolCall:
                var call = chunk.ToolCall;
                var open = Ensure(events, Kind.Call, $"call:{call.Index}", created =>
                {
                    created.CallId = call.Id.Length > 0 ? call.Id : NewId("call");
                    created.Name = call.Name;
                });
                if (call.ArgumentsDelta.Length > 0)
                {
                    open.Text.Append(call.ArgumentsDelta);
                    events.Add(Event("response.function_call_arguments.delta", e => Fill(e, open, delta: call.ArgumentsDelta)));
                }

                break;
        }

        return events;
    }

    /// <summary>The engine finished: the open item closes, then the terminal event (<c>completed</c>, or <c>incomplete</c> when the token limit stopped it).</summary>
    public IReadOnlyList<JsonObject> Complete(Finish finish)
    {
        var events = new List<JsonObject>();
        Close(events);
        var usage = finish.Usage ?? new Usage();
        if (finish.Reason == FinishReason.Cancelled)
        {
            Final = Build("cancelled", _output, usage, null, null);
            return events;
        }

        var incomplete = finish.Reason == FinishReason.Length;
        var final = Final = Build(incomplete ? "incomplete" : "completed", _output, usage, null, incomplete ? "max_output_tokens" : null);
        events.Add(Event(incomplete ? "response.incomplete" : "response.completed", e => e["response"] = final.DeepClone()));
        return events;
    }

    /// <summary>The generation broke after the stream began: what was finished stays, the open item is dropped.</summary>
    public IReadOnlyList<JsonObject> Fail(string code, string message)
    {
        _open = null;
        var final = Final = Build("failed", _output, null, new JsonObject { ["code"] = code, ["message"] = message }, null);
        return [Event("response.failed", e => e["response"] = final.DeepClone())];
    }

    /// <summary>Somebody cancelled the response: what was finished stays, the open item is dropped. No event: the stream just ends.</summary>
    public JsonObject Cancel()
    {
        _open = null;
        return Final = Build("cancelled", _output, null, null, null);
    }

    private OpenItem Ensure(List<JsonObject> events, Kind kind, string key, Action<OpenItem>? init = null)
    {
        if (_open is { } current && current.Key == key)
        {
            return current;
        }

        Close(events);
        var open = new OpenItem(kind, NewId(kind switch { Kind.Reasoning => "rs", Kind.Message => "msg", _ => "fc" }), _output.Count, key);
        init?.Invoke(open);
        _open = open;

        events.Add(Event("response.output_item.added", e =>
        {
            e["output_index"] = open.Index;
            e["item"] = Item(open, done: false);
        }));
        if (kind != Kind.Call)
        {
            events.Add(Event("response.content_part.added", e =>
            {
                Fill(e, open);
                e["part"] = Part(open, "");
            }));
        }

        return open;
    }

    private void Close(List<JsonObject> events)
    {
        if (_open is not { } open)
        {
            return;
        }

        var text = open.Text.ToString();
        switch (open.Kind)
        {
            case Kind.Reasoning:
                events.Add(Event("response.reasoning_text.done", e =>
                {
                    Fill(e, open);
                    e["text"] = text;
                }));
                events.Add(Event("response.content_part.done", e =>
                {
                    Fill(e, open);
                    e["part"] = Part(open, text);
                }));
                break;
            case Kind.Message:
                events.Add(Event("response.output_text.done", e =>
                {
                    Fill(e, open);
                    e["text"] = text;
                    e["logprobs"] = new JsonArray();
                }));
                events.Add(Event("response.content_part.done", e =>
                {
                    Fill(e, open);
                    e["part"] = Part(open, text);
                }));
                break;
            default:
                events.Add(Event("response.function_call_arguments.done", e =>
                {
                    e["item_id"] = open.Id;
                    e["output_index"] = open.Index;
                    e["name"] = open.Name;
                    e["arguments"] = Arguments(open);
                }));
                break;
        }

        var item = Item(open, done: true);
        _output.Add(item.DeepClone());
        events.Add(Event("response.output_item.done", e =>
        {
            e["output_index"] = open.Index;
            e["item"] = item;
        }));
        _open = null;
    }

    private static JsonObject Item(OpenItem open, bool done)
    {
        var text = open.Text.ToString();
        return open.Kind switch
        {
            Kind.Reasoning => new JsonObject
            {
                ["id"] = open.Id,
                ["type"] = "reasoning",
                ["summary"] = new JsonArray(),
                ["content"] = done ? new JsonArray(Part(open, text)) : new JsonArray(),
            },
            Kind.Message => new JsonObject
            {
                ["id"] = open.Id,
                ["type"] = "message",
                ["status"] = done ? "completed" : "in_progress",
                ["role"] = "assistant",
                ["content"] = done ? new JsonArray(Part(open, text)) : new JsonArray(),
            },
            _ => new JsonObject
            {
                ["id"] = open.Id,
                ["type"] = "function_call",
                ["status"] = done ? "completed" : "in_progress",
                ["call_id"] = open.CallId,
                ["name"] = open.Name,
                ["arguments"] = done ? Arguments(open) : "",
            },
        };
    }

    // A call without arguments is "{}": a client parses what it gets.
    private static string Arguments(OpenItem open) => open.Text.Length == 0 ? "{}" : open.Text.ToString();

    private static JsonObject Part(OpenItem open, string text) => open.Kind == Kind.Reasoning
        ? new JsonObject { ["type"] = "reasoning_text", ["text"] = text }
        : new JsonObject { ["type"] = "output_text", ["text"] = text, ["annotations"] = new JsonArray() };

    private static void Fill(JsonObject e, OpenItem open, string? delta = null)
    {
        e["item_id"] = open.Id;
        e["output_index"] = open.Index;
        if (open.Kind != Kind.Call)
        {
            e["content_index"] = 0;
        }

        if (delta is not null)
        {
            e["delta"] = delta;
        }
    }

    private JsonObject Event(string type, Action<JsonObject> fill)
    {
        var data = new JsonObject { ["type"] = type, ["sequence_number"] = _sequence++ };
        fill(data);
        return data;
    }

    private JsonObject Build(string status, JsonArray output, Usage? usage, JsonObject? error, string? incompleteReason)
    {
        var body = new JsonObject
        {
            ["id"] = Id,
            ["object"] = "response",
            ["created_at"] = CreatedAt,
            ["status"] = status,
            ["error"] = error,
            ["incomplete_details"] = incompleteReason is null ? null : new JsonObject { ["reason"] = incompleteReason },
            ["model"] = Model,
            ["output"] = output.DeepClone(),
        };
        foreach (var (name, value) in _echo)
        {
            body[name] = value?.DeepClone();
        }

        body["usage"] = usage is null
            ? null
            : new JsonObject
            {
                ["input_tokens"] = usage.PromptTokens,
                ["input_tokens_details"] = new JsonObject { ["cached_tokens"] = 0 },
                ["output_tokens"] = usage.CompletionTokens,
                ["output_tokens_details"] = new JsonObject { ["reasoning_tokens"] = 0 },
                ["total_tokens"] = usage.PromptTokens + usage.CompletionTokens,
            };
        return body;
    }
}
