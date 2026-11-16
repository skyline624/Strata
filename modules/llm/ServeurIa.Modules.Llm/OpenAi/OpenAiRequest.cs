using System.Text.Json;

namespace ServeurIa.Modules.Llm.OpenAi;

// Request bodies of the OpenAI API, deserialized with snake_case names. Fields that take several shapes stay JsonElement.

public sealed class ChatRequest
{
    public string? Model { get; set; }

    public List<ChatMessageDto>? Messages { get; set; }

    public List<ToolDto>? Tools { get; set; }

    /// <summary>"auto" | "none" | "required" | {"type":"function","function":{"name":...}}.</summary>
    public JsonElement? ToolChoice { get; set; }

    public double? Temperature { get; set; }

    public double? TopP { get; set; }

    /// <summary>Not in the OpenAI API, but the local-model clients send it.</summary>
    public int? TopK { get; set; }

    public long? Seed { get; set; }

    public double? PresencePenalty { get; set; }

    public double? FrequencyPenalty { get; set; }

    public int? MaxTokens { get; set; }

    public int? MaxCompletionTokens { get; set; }

    /// <summary>A string or an array of strings.</summary>
    public JsonElement? Stop { get; set; }

    public bool? Stream { get; set; }

    public StreamOptionsDto? StreamOptions { get; set; }

    public string? ReasoningEffort { get; set; }

    public int? N { get; set; }
}

public sealed class StreamOptionsDto
{
    public bool? IncludeUsage { get; set; }
}

public sealed class ChatMessageDto
{
    public string? Role { get; set; }

    /// <summary>A string, an array of parts (text, image_url), or null on an assistant message with tool calls.</summary>
    public JsonElement? Content { get; set; }

    public List<ToolCallDto>? ToolCalls { get; set; }

    public string? ToolCallId { get; set; }

    public string? Name { get; set; }

    /// <summary>Echoed back by clients that keep the model's reasoning in the history.</summary>
    public string? ReasoningContent { get; set; }
}

public sealed class ToolCallDto
{
    public string? Id { get; set; }

    public string? Type { get; set; }

    public FunctionCallDto? Function { get; set; }
}

public sealed class FunctionCallDto
{
    public string? Name { get; set; }

    public string? Arguments { get; set; }
}

public sealed class ToolDto
{
    public string? Type { get; set; }

    public FunctionDefinitionDto? Function { get; set; }
}

public sealed class FunctionDefinitionDto
{
    public string? Name { get; set; }

    public string? Description { get; set; }

    public JsonElement? Parameters { get; set; }
}

public sealed class CompletionRequest
{
    public string? Model { get; set; }

    /// <summary>A string, or an array holding one string.</summary>
    public JsonElement? Prompt { get; set; }

    public double? Temperature { get; set; }

    public double? TopP { get; set; }

    public int? TopK { get; set; }

    public long? Seed { get; set; }

    public double? PresencePenalty { get; set; }

    public double? FrequencyPenalty { get; set; }

    public int? MaxTokens { get; set; }

    public JsonElement? Stop { get; set; }

    public bool? Stream { get; set; }

    public StreamOptionsDto? StreamOptions { get; set; }

    public int? N { get; set; }
}
