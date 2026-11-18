using System.Text.Json;
using ServeurIa.Core.Access;
using ServeurIa.Modules.Osint.Domain;

namespace ServeurIa.Modules.Osint;

/// <summary>The account behind a request, as the service needs it.</summary>
public readonly record struct OsintCaller(Guid AccountId, AccountRole Role);

/// <summary>
/// <c>Kind</c>: domain, ip, netblock, asn, email, username, personName or phone. <c>Mode</c>: passive (default) or active (admins only).
/// <c>Acknowledged</c> is the declaration, required for a natural person, of a legitimate purpose and of the applicable law.
/// <c>Modules</c> narrows the scan to some SpiderFoot modules (<c>GET /api/osint/modules</c>).
/// </summary>
public sealed record StartScanBody(string? Target, string? Kind, string? Purpose, string? Mode = null, bool? Acknowledged = null, List<string>? Modules = null);

public sealed record SettingsBody(bool? Enabled = null, int? RetentionDays = null, int? ScansPerDay = null, int? MaxConcurrentScans = null, int? MaxScanMinutes = null, bool? IncludeKeyModules = null);

public sealed record ScanDto(
    Guid Id,
    string Target,
    string Kind,
    string Purpose,
    string Mode,
    bool NaturalPerson,
    DateTimeOffset? AcknowledgedAt,
    IReadOnlyList<string> Modules,
    string State,
    string? Error,
    DateTimeOffset CreatedAt,
    DateTimeOffset? StartedAt,
    DateTimeOffset? EndedAt,
    int FindingCount,
    IReadOnlyDictionary<string, int> Summary);

public sealed record FindingDto(Guid Id, string Type, string Data, string Source, string Module, int Confidence, int Risk, DateTimeOffset FirstSeen);

public sealed record ResultsDto(int Total, IReadOnlyList<FindingDto> Items);

public sealed record ModuleDto(string Name, string Description, bool Passive, bool Active, bool NeedsKey, bool Slow, IReadOnlyList<string> Categories);

public sealed record AuditDto(Guid Id, DateTimeOffset At, Guid? AccountId, string? AccountName, string Action, string? Target, string? Purpose, Guid? ScanId, string? Detail);

public static class OsintViews
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static ScanDto ToDto(OsintScan s) => new(
        s.Id,
        s.Target,
        s.Kind.ToString(),
        s.Purpose,
        s.Mode.ToString(),
        TargetGuard.IsPerson(s.Kind),
        s.AcknowledgedAt,
        JsonSerializer.Deserialize<string[]>(s.ModulesJson, Json) ?? [],
        s.State.ToString(),
        s.Error,
        s.CreatedAt,
        s.StartedAt,
        s.EndedAt,
        s.FindingCount,
        JsonSerializer.Deserialize<Dictionary<string, int>>(s.SummaryJson, Json) ?? []);

    public static FindingDto ToDto(OsintFinding f) => new(f.Id, f.Type, f.Data, f.Source, f.Module, f.Confidence, f.Risk, f.FirstSeen);

    public static AuditDto ToDto(OsintAuditEntry a) => new(a.Id, a.At, a.AccountId, a.AccountName, a.Action, a.Target, a.Purpose, a.ScanId, a.Detail);

    public static ModuleDto ToDto(SpiderFootModule m) => new(m.Name, m.Description, m.Passive, !m.Unavailable, m.NeedsKey, m.Slow, m.Categories);
}
