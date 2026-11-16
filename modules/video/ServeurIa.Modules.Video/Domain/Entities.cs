using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Video.Domain;

public enum SequenceMode
{
    Text,
    Frames,
    References,
    Continuation,
}

/// <summary>State of a sequence or a montage; it follows its task.</summary>
public enum JobState
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// <summary>One generation request. <see cref="ParamsJson"/> keeps what the caller asked (see <c>SequenceBody</c>), to reuse it.</summary>
public sealed class Sequence : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string EngineId { get; set; } = "";

    public string ModelId { get; set; } = "";

    public SequenceMode Mode { get; set; }

    public string ParamsJson { get; set; } = "{}";

    public JobState State { get; set; }

    public Guid TaskId { get; set; }

    public Guid? MediaId { get; set; }

    public Guid? ParentSequenceId { get; set; }

    /// <summary>The seed the engine used (it reports it even when none was asked). Stored signed: seeds above 2^63 are refused.</summary>
    public long? Seed { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? EndedAt { get; set; }

    public string? Error { get; set; }
}

/// <summary>A LoRA file on the server, imported from a local path (no copy) or uploaded.</summary>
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

    /// <summary>Free JSON object: trigger words, description of the character...</summary>
    public string CardJson { get; set; } = "{}";

    public DateTimeOffset CreatedAt { get; set; }
}

public sealed class Montage : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    /// <summary>JSON <c>List&lt;MontageItem&gt;</c>.</summary>
    public string ItemsJson { get; set; } = "[]";

    public Guid? MusicMediaId { get; set; }

    /// <summary><c>720p</c> or <c>1080p</c>.</summary>
    public string Profile { get; set; } = "720p";

    public JobState State { get; set; }

    public Guid TaskId { get; set; }

    public Guid? MediaId { get; set; }

    public string? Error { get; set; }

    public DateTimeOffset CreatedAt { get; set; }
}
