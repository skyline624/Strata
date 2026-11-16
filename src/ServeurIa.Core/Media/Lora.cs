using ServeurIa.Core.Access;

namespace ServeurIa.Core.Media;

/// <summary>A LoRA file on the server, imported from a local path (no copy) or uploaded. Shared by the Video and Image modules.</summary>
public sealed class Lora : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    /// <summary>The model it was trained for, a video or an image model (informational).</summary>
    public string BaseModel { get; set; } = "";

    public string Path { get; set; } = "";

    public long Bytes { get; set; }

    /// <summary>Empty until the background hash is done.</summary>
    public string Sha256 { get; set; } = "";

    /// <summary>
    /// JSON object: <c>step</c> (string, training step), <c>recommendedWeight</c> (number), <c>note</c> (string), then
    /// any free key (trigger words, description of the character...).
    /// </summary>
    public string CardJson { get; set; } = "{}";

    public DateTimeOffset CreatedAt { get; set; }
}
