namespace ServeurIa.Core.Llm;

/// <summary>In-process access to an LLM engine (no HTTP): modules that need text generation use this.</summary>
public interface ILlmClient
{
    /// <summary>Streams the generated text (<paramref name="maxTokens"/> caps the answer; null leaves the engine default), queued for the current request's account. <paramref name="model"/> null lets the scheduler pick any LLM engine.</summary>
    IAsyncEnumerable<string> CompleteAsync(string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, CancellationToken ct = default);

    /// <summary>Same, for background work that has no current account.</summary>
    IAsyncEnumerable<string> CompleteAsync(Guid accountId, string? model, IReadOnlyList<(string role, string text)> messages, int? maxTokens = null, CancellationToken ct = default);
}
