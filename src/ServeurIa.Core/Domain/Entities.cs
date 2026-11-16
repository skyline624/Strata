using ServeurIa.Core.Access;

namespace ServeurIa.Core.Domain;

public sealed class Account
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public string UserName { get; set; } = "";

    public string PasswordHash { get; set; } = "";

    public AccountRole Role { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? DisabledAt { get; set; }
}

public sealed class ApiKey
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    /// <summary>First characters of the secret; shown in lists and used to find the row.</summary>
    public string Prefix { get; set; } = "";

    /// <summary>SHA-256 hex of the secret.</summary>
    public string Hash { get; set; } = "";

    public string[] Scopes { get; set; } = [];

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? LastUsedAt { get; set; }

    public DateTimeOffset? RevokedAt { get; set; }
}

/// <summary>Key/value JSON store for modules, profiles and the active profile.</summary>
public sealed class Setting
{
    public string Key { get; set; } = "";

    public string JsonValue { get; set; } = "null";
}

public enum TaskState
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

public enum TaskPriority
{
    Interactive,
    Batch,
}

public sealed class TaskRecord : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Module { get; set; } = "";

    public string Kind { get; set; } = "";

    public TaskPriority Priority { get; set; }

    public TaskState State { get; set; }

    public long ProgressDone { get; set; }

    public long ProgressTotal { get; set; }

    public string? Stage { get; set; }

    public string? ResultJson { get; set; }

    public string? Error { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? StartedAt { get; set; }

    public DateTimeOffset? EndedAt { get; set; }
}

public enum ModelSource
{
    Downloaded,
    Imported,
}

public enum ModelState
{
    Pending,
    Downloading,
    Verifying,
    Ready,
    Failed,
}

/// <summary>One file of a model (a model can have several shards).</summary>
public sealed class ModelRecord
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public string EngineId { get; set; } = "";

    public string ModelId { get; set; } = "";

    /// <summary>Path of the file inside the model, as in the manifest.</summary>
    public string FilePath { get; set; } = "";

    /// <summary>Absolute local path of the file.</summary>
    public string Path { get; set; } = "";

    public long Bytes { get; set; }

    public long BytesDone { get; set; }

    public string Sha256 { get; set; } = "";

    public ModelSource Source { get; set; }

    public DateTimeOffset? VerifiedAt { get; set; }

    public ModelState State { get; set; }

    public string? Error { get; set; }
}

public sealed class LicenseAcceptance
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string EngineId { get; set; } = "";

    public string ModelId { get; set; } = "";

    public string LicenseId { get; set; } = "";

    public DateTimeOffset AcceptedAt { get; set; }
}

public sealed class AuditLogEntry
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid? AccountId { get; set; }

    public string Action { get; set; } = "";

    public string? Detail { get; set; }

    public DateTimeOffset At { get; set; }
}
