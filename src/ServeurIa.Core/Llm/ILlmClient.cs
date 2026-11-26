namespace ServeurIa.Core.Llm;

/// <summary>
/// How a completion is sampled and shaped. Everything is optional; the default is the engine's own behaviour.
/// There is no JSON field in the engine contract (<c>llm.proto</c>): <see cref="Json"/> asks the model for JSON with an
/// instruction, and the caller checks the answer (see <see cref="LlmJson"/>).
/// </summary>
public sealed record LlmOptions
{
    /// <summary>Sampling temperature; null leaves the engine default.</summary>
    public float? Temperature { get; init; }

    /// <summary>The answer must be one JSON object: an instruction is added to the conversation.</summary>
    public bool Json { get; init; }

    /// <summary>No thinking phase (reasoning effort <c>none</c>): a short structured answer does not need one.</summary>
    public bool ReasoningOff { get; init; }

    /// <summary>When no model is named, reuse a ready model before considering the configured default.</summary>
    public bool PreferReadyModel { get; init; }

    /// <summary>The generation stops before any of these strings.</summary>
    public IReadOnlyList<string>? Stop { get; init; }
}

/// <summary>A function the model may call. <see cref="ParametersJson"/> is a JSON schema object.</summary>
public sealed record LlmTool(string Name, string Description, string ParametersJson = """{"type":"object","properties":{}}""");

/// <summary>A call the model made: <see cref="ArgumentsJson"/> is the JSON object of its arguments.</summary>
public sealed record LlmToolCall(string Id, string Name, string ArgumentsJson);

/// <summary>An image sent to a model that can read images (<see cref="MimeType"/> is <c>image/png</c>, <c>image/jpeg</c>…).</summary>
public sealed record LlmImage(byte[] Data, string MimeType);

/// <summary>No installed language model can serve the request (for example an image to read and no vision model).</summary>
public sealed class LlmUnavailableException(string message) : Exception(message);

/// <summary>
/// One turn of a conversation that may carry tool calls. An assistant turn lists the calls it made (<see cref="ToolCalls"/>);
/// a tool turn (<c>role</c> = <c>tool</c>) answers one of them (<see cref="ToolCallId"/>) with its result as <see cref="Text"/>.
/// <see cref="Images"/> go after the text of a user turn; with <c>model</c> null, <see cref="ILlmClient.ChatAsync"/> then picks a model that reads images
/// (<see cref="LlmUnavailableException"/> when there is none).
/// </summary>
public sealed record LlmMessage(string Role, string Text, IReadOnlyList<LlmToolCall>? ToolCalls = null, string? ToolCallId = null, IReadOnlyList<LlmImage>? Images = null);

/// <summary>What a tool-capable completion produced once it is finished.</summary>
public sealed record LlmReply(string Text, IReadOnlyList<LlmToolCall> ToolCalls, string FinishReason);

/// <summary>In-process access to an LLM engine (no HTTP): modules that need text generation use this.</summary>
public interface ILlmClient
{
    /// <summary>Streams the generated text (<paramref name="maxTokens"/> caps the answer; null leaves the engine default), queued for the current request's account. <paramref name="model"/> null lets the scheduler pick any LLM engine.</summary>
    IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default);

    /// <summary>Same, for background work that has no current account.</summary>
    IAsyncEnumerable<string> CompleteAsync(Guid accountId, string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default);

    /// <summary>
    /// A completion that may call tools: the model's text and the calls it made (the finish reason is <c>tool_calls</c> when it wants
    /// their results). <paramref name="toolChoice"/> is <c>auto</c>, <c>none</c>, <c>required</c> or a tool name; null leaves the
    /// engine default. The caller runs the tools and continues with a new call that adds the assistant and tool turns.
    /// </summary>
    Task<LlmReply> ChatAsync(Guid accountId, string? model, IReadOnlyList<LlmMessage> messages, IReadOnlyList<LlmTool> tools, string? toolChoice = null, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default);
}
