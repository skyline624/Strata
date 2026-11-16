using System.Text.Json;

namespace ServeurIa.Modules.Llm.Anthropic;

// Request bodies of the Anthropic Messages API, deserialized with snake_case names.

public sealed class MessagesRequest
{
    public string? Model { get; set; }

    public int? MaxTokens { get; set; }

    public List<AnthropicMessageDto>? Messages { get; set; }

    /// <summary>A string or an array of text blocks.</summary>
    public JsonElement? System { get; set; }

    public List<AnthropicToolDto>? Tools { get; set; }

    /// <summary>{"type":"auto"|"any"|"none"|"tool","name":...}.</summary>
    public JsonElement? ToolChoice { get; set; }

    public double? Temperature { get; set; }

    public double? TopP { get; set; }

    public int? TopK { get; set; }

    public List<string>? StopSequences { get; set; }

    public bool? Stream { get; set; }

    public ThinkingDto? Thinking { get; set; }

    public OutputConfigDto? OutputConfig { get; set; }
}

public sealed class OutputConfigDto
{
    /// <summary><c>low</c>, <c>medium</c>, <c>high</c>, <c>xhigh</c> or <c>max</c>.</summary>
    public string? Effort { get; set; }
}

public sealed class AnthropicMessageDto
{
    public string? Role { get; set; }

    /// <summary>A string or an array of content blocks (text, image, tool_use, tool_result, thinking).</summary>
    public JsonElement? Content { get; set; }
}

public sealed class AnthropicToolDto
{
    public string? Name { get; set; }

    public string? Description { get; set; }

    /// <summary>Absent on the provider-run tools (web search...), which this server cannot run.</summary>
    public JsonElement? InputSchema { get; set; }
}

public sealed class ThinkingDto
{
    /// <summary><c>enabled</c>, <c>disabled</c> or <c>adaptive</c>.</summary>
    public string? Type { get; set; }

    public int? BudgetTokens { get; set; }
}
