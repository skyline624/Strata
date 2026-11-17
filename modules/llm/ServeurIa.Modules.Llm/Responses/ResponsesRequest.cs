using System.Text.Json;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>
/// <c>POST /v1/responses</c> body, snake_case. What the engines cannot do (text formats, include, truncation, prompt caching...) is not
/// modelled and so ignored. <see cref="Input"/> is a string or an array of items, <see cref="Tools"/> are kept raw: only the function ones are used.
/// </summary>
public sealed class ResponsesRequest
{
    public string? Model { get; set; }

    public JsonElement? Input { get; set; }

    public string? Instructions { get; set; }

    public List<JsonElement>? Tools { get; set; }

    /// <summary>"auto" | "none" | "required" | {"type":"function","name":...}.</summary>
    public JsonElement? ToolChoice { get; set; }

    public double? Temperature { get; set; }

    public double? TopP { get; set; }

    public int? MaxOutputTokens { get; set; }

    public bool? Stream { get; set; }

    /// <summary>Default true, as in the OpenAI API: the response is kept for <c>GET</c> and <c>previous_response_id</c>.</summary>
    public bool? Store { get; set; }

    public bool? Background { get; set; }

    public string? PreviousResponseId { get; set; }

    public ResponsesReasoningDto? Reasoning { get; set; }

    public bool? ParallelToolCalls { get; set; }

    public JsonElement? Metadata { get; set; }

    public string? User { get; set; }
}

public sealed class ResponsesReasoningDto
{
    public string? Effort { get; set; }

    public string? Summary { get; set; }
}
