using System.Text.Json;
using System.Text.Json.Serialization;
using ServeurIa.Modules.Image.Domain;

namespace ServeurIa.Modules.Image;

/// <summary>A library image given to a generation, with the role the engine gives it: <c>edit</c> (image-to-image source), <c>subject</c>, <c>style</c> or none.</summary>
public sealed record ReferenceBody(Guid MediaId, string? Role = null);

public sealed record LoraBody(Guid LoraId, float Weight = 1);

/// <summary>
/// What a caller asks for. Everything but the prompt is optional: zero or missing sizes, steps, guidance and count are the engine's
/// defaults (one image). Media are ids of the library. Image i of a batch uses seed + i.
/// </summary>
public sealed record GenerationBody(
    string? Model = null,
    string? Prompt = null,
    string? NegativePrompt = null,
    List<ReferenceBody>? References = null,
    float? Strength = null,
    uint? Width = null,
    uint? Height = null,
    uint? Steps = null,
    float? Guidance = null,
    long? Seed = null,
    uint? Count = null,
    List<LoraBody>? Loras = null);

public sealed record GenerationDto(
    Guid Id,
    string EngineId,
    string ModelId,
    string State,
    Guid TaskId,
    IReadOnlyList<Guid> MediaIds,
    long? Seed,
    JsonElement Params,
    DateTimeOffset CreatedAt,
    DateTimeOffset? EndedAt,
    string? Error);

public static class Views
{
    /// <summary>Web defaults; nulls are left out so the stored parameters read back as the caller sent them.</summary>
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web) { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull };

    public static List<Guid> MediaIds(Generation g) => JsonSerializer.Deserialize<List<Guid>>(g.MediaIdsJson) ?? [];

    public static GenerationDto ToDto(Generation g) => new(
        g.Id,
        g.EngineId,
        g.ModelId,
        g.State.ToString(),
        g.TaskId,
        MediaIds(g),
        g.Seed,
        JsonSerializer.Deserialize<JsonElement>(g.ParamsJson),
        g.CreatedAt,
        g.EndedAt,
        g.Error);
}
