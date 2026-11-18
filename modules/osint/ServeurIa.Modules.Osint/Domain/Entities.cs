using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Osint.Domain;

/// <summary>What a target is. The last four are natural persons: they have their own guardrails.</summary>
public enum OsintTargetKind
{
    Domain,
    Ip,
    Netblock,
    Asn,
    Email,
    Username,
    PersonName,
    Phone,
}

public enum OsintMode
{
    Passive,
    Active,
}

public enum OsintScanState
{
    Starting,
    Running,
    Stopping,
    Finished,
    Failed,
    Aborted,
}

/// <summary>One SpiderFoot scan, asked by one account. Its findings are copied here when it ends; SpiderFoot then forgets it.</summary>
public sealed class OsintScan : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    /// <summary>Normalised (lower case, no trailing dot).</summary>
    public string Target { get; set; } = "";

    public OsintTargetKind Kind { get; set; }

    /// <summary>Why the account analyses this target: required, free text.</summary>
    public string Purpose { get; set; } = "";

    public OsintMode Mode { get; set; }

    /// <summary>When the account declared a legitimate purpose and the applicable law, for a natural person; null otherwise.</summary>
    public DateTimeOffset? AcknowledgedAt { get; set; }

    /// <summary>JSON <c>string[]</c>: the SpiderFoot modules the scan runs.</summary>
    public string ModulesJson { get; set; } = "[]";

    public OsintScanState State { get; set; }

    public string? SpiderFootId { get; set; }

    public string? Error { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? StartedAt { get; set; }

    public DateTimeOffset? EndedAt { get; set; }

    public int FindingCount { get; set; }

    /// <summary>JSON object: number of findings per type.</summary>
    public string SummaryJson { get; set; } = "{}";
}

public sealed class OsintFinding : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public Guid ScanId { get; set; }

    /// <summary>The SpiderFoot event type, e.g. <c>INTERNET_NAME</c>.</summary>
    public string Type { get; set; } = "";

    public string Data { get; set; } = "";

    /// <summary>The data of the event this one comes from.</summary>
    public string Source { get; set; } = "";

    public string Module { get; set; } = "";

    public int Confidence { get; set; }

    public int Risk { get; set; }

    public DateTimeOffset FirstSeen { get; set; }
}

/// <summary>
/// Who asked what, when, and why. Append only: the API has no route to change or delete it, and the database refuses an UPDATE or a DELETE
/// (triggers of the <c>Osint</c> migration). Not account-owned (an administrator reads it) and not linked to the account, so it outlives it.
/// </summary>
public sealed class OsintAuditEntry
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public DateTimeOffset At { get; set; }

    public Guid? AccountId { get; set; }

    /// <summary>The user name at that time.</summary>
    public string? AccountName { get; set; }

    public string Action { get; set; } = "";

    public string? Target { get; set; }

    public string? Purpose { get; set; }

    public Guid? ScanId { get; set; }

    public string? Detail { get; set; }
}

/// <summary>Admin settings, stored under the key <c>osint.settings</c>.</summary>
public sealed class OsintSettings
{
    public const string Key = "osint.settings";

    /// <summary>Off until an administrator turns it on.</summary>
    public bool Enabled { get; set; }

    /// <summary>Days a finished scan and its findings are kept (the audit is kept).</summary>
    public int RetentionDays { get; set; } = 30;

    /// <summary>Scans an account may start in 24 hours.</summary>
    public int ScansPerDay { get; set; } = 10;

    public int MaxConcurrentScans { get; set; } = 2;

    /// <summary>A scan that runs longer is stopped.</summary>
    public int MaxScanMinutes { get; set; } = 120;

    /// <summary>Run the SpiderFoot modules that need a third-party API key (they only work if the key is set in SpiderFoot).</summary>
    public bool IncludeKeyModules { get; set; }
}
