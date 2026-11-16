namespace ServeurIa.Engine.Sdk;

/// <summary>What an engine tells the Brain about itself (returned by <c>Describe</c>).</summary>
public sealed class EngineOptions
{
    public required string Module { get; init; }

    public string Version { get; init; } = "0.0.0";

    public IReadOnlyList<string> Capabilities { get; init; } = [];
}
