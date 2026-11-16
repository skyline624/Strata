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

    /// <summary>The generation stops before any of these strings.</summary>
    public IReadOnlyList<string>? Stop { get; init; }
}

/// <summary>In-process access to an LLM engine (no HTTP): modules that need text generation use this.</summary>
public interface ILlmClient
{
    /// <summary>Streams the generated text (<paramref name="maxTokens"/> caps the answer; null leaves the engine default), queued for the current request's account. <paramref name="model"/> null lets the scheduler pick any LLM engine.</summary>
    IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default);

    /// <summary>Same, for background work that has no current account.</summary>
    IAsyncEnumerable<string> CompleteAsync(Guid accountId, string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, LlmOptions? options = null, CancellationToken ct = default);
}
