using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

/// <summary>A media file given to a generation, with the role the engine gives it (<c>structure</c>, <c>character</c>, <c>style</c> or none).</summary>
public sealed record ReferenceBody(Guid MediaId, string? Role = null);

public sealed record LoraBody(Guid LoraId, float Weight = 1);

/// <summary>
/// What a caller asks for. Everything but the prompt is optional: the mode is inferred (parent: continuation, references,
/// frames, else text) and zero or missing sizes, frames, fps and steps are the engine's defaults. Media are ids of the library.
/// </summary>
public sealed record SequenceBody(
    string? Model = null,
    string? Mode = null,
    string? Prompt = null,
    string? NegativePrompt = null,
    Guid? FirstFrameMediaId = null,
    Guid? LastFrameMediaId = null,
    List<ReferenceBody>? References = null,
    Guid? AudioMediaId = null,
    Guid? ParentSequenceId = null,
    List<LoraBody>? Loras = null,
    uint? Width = null,
    uint? Height = null,
    uint? Frames = null,
    uint? Fps = null,
    uint? Steps = null,
    long? Seed = null,
    float? Guidance = null,
    bool? Turbo = null);

/// <summary>One clip of a montage. <see cref="Transition"/> is how it comes in after the previous clip: <c>cut</c> or <c>fade</c>.</summary>
public sealed record MontageItemBody(Guid? SequenceId = null, Guid? MediaId = null, string? Transition = null, double? TransitionSeconds = null);

public sealed record MontageBody(string? Name, List<MontageItemBody>? Items, Guid? MusicMediaId = null, string? Profile = null);

/// <summary>A montage clip as stored: resolved to a library video.</summary>
public sealed record MontageItem(Guid MediaId, Guid? SequenceId, string Transition, double TransitionSeconds);

public sealed record ImportLoraBody(string? Name, string? BaseModel, string? Path, JsonElement? Card);

public sealed record SequenceDto(
    Guid Id,
    string EngineId,
    string ModelId,
    string Mode,
    string State,
    Guid TaskId,
    Guid? MediaId,
    Guid? ParentSequenceId,
    long? Seed,
    JsonElement Params,
    DateTimeOffset CreatedAt,
    DateTimeOffset? EndedAt,
    string? Error);

public sealed record LoraDto(Guid Id, string Name, string BaseModel, long Bytes, string Sha256, JsonElement Card, string Source, DateTimeOffset CreatedAt);

public sealed record MontageDto(
    Guid Id,
    string Name,
    JsonElement Items,
    Guid? MusicMediaId,
    string Profile,
    string State,
    Guid TaskId,
    Guid? MediaId,
    string? Error,
    DateTimeOffset CreatedAt);

public static class Views
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static SequenceDto ToDto(Sequence s) => new(
        s.Id,
        s.EngineId,
        s.ModelId,
        s.Mode.ToString().ToLowerInvariant(),
        s.State.ToString(),
        s.TaskId,
        s.MediaId,
        s.ParentSequenceId,
        s.Seed,
        JsonSerializer.Deserialize<JsonElement>(s.ParamsJson),
        s.CreatedAt,
        s.EndedAt,
        s.Error);

    public static LoraDto ToDto(Lora l, string uploadDir) => new(
        l.Id,
        l.Name,
        l.BaseModel,
        l.Bytes,
        l.Sha256,
        JsonSerializer.Deserialize<JsonElement>(l.CardJson),
        l.Path.StartsWith(uploadDir, StringComparison.OrdinalIgnoreCase) ? "uploaded" : "imported",
        l.CreatedAt);

    public static MontageDto ToDto(Montage m) => new(
        m.Id,
        m.Name,
        JsonSerializer.Deserialize<JsonElement>(m.ItemsJson),
        m.MusicMediaId,
        m.Profile,
        m.State.ToString(),
        m.TaskId,
        m.MediaId,
        m.Error,
        m.CreatedAt);

    /// <summary>The rows of one account, seen from background code (no current account there) as well as from a request.</summary>
    public static IQueryable<T> OwnedBy<T>(this IQueryable<T> rows, Guid accountId)
        where T : class, IAccountOwned =>
        rows.IgnoreQueryFilters().Where(r => r.AccountId == accountId);
}
