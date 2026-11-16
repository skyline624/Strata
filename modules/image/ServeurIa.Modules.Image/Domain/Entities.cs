using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Image.Domain;

/// <summary>
/// One generation request and the images it made. <see cref="ParamsJson"/> keeps what the caller asked (see <c>GenerationBody</c>),
/// to reuse it; <see cref="MediaIdsJson"/> is the JSON array of library ids, which grows as each image is finished.
/// </summary>
public sealed class Generation : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string EngineId { get; set; } = "";

    public string ModelId { get; set; } = "";

    public string ParamsJson { get; set; } = "{}";

    public JobState State { get; set; }

    public Guid TaskId { get; set; }

    public string MediaIdsJson { get; set; } = "[]";

    /// <summary>The seed of the first image (the engine reports it even when none was asked); image i used seed + i.</summary>
    public long? Seed { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? EndedAt { get; set; }

    public string? Error { get; set; }
}
