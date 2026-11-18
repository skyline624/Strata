using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Access;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Osint.Domain;

namespace ServeurIa.Modules.Osint;

/// <summary>Resolves a host name; replaced in tests.</summary>
public interface IOsintResolver
{
    Task<IReadOnlyList<IPAddress>> ResolveAsync(string host, CancellationToken ct);
}

internal sealed class SystemResolver : IOsintResolver
{
    public async Task<IReadOnlyList<IPAddress>> ResolveAsync(string host, CancellationToken ct)
    {
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromSeconds(5));
            return await Dns.GetHostAddressesAsync(host, timeout.Token);
        }
        catch (Exception e) when (e is System.Net.Sockets.SocketException or OperationCanceledException && !ct.IsCancellationRequested)
        {
            return [];
        }
    }
}

/// <summary>
/// The OSINT scans: the guardrails (module on, purpose, natural persons, public targets, quotas), the audit, the follow-up of SpiderFoot
/// and the retention. Every rule lives here, so the HTTP API and the MCP tools cannot differ.
/// </summary>
public sealed class OsintService(IServiceScopeFactory scopes, SpiderFootClient spiderFoot, ISettingsStore settingsStore, IOsintResolver resolver, TimeProvider time, ILogger<OsintService> log, Microsoft.Extensions.Options.IOptions<OsintOptions> options)
{
    public const int MaxFindingsPerScan = 20_000;

    private const int MaxDataLength = 4_000;

    private static readonly HashSet<string> PublicDomainModules = new(StringComparer.Ordinal) { "sfp_crt", "sfp_dnsresolve" };
    private static readonly TimeSpan CatalogTtl = TimeSpan.FromMinutes(10);

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    // Never stored: SpiderFoot types whose data is a secret.
    private static readonly HashSet<string> SecretTypes = new(StringComparer.Ordinal) { "PASSWORD_COMPROMISED", "HASH_COMPROMISED" };

    private IReadOnlyList<SpiderFootModule>? _catalog;

    private DateTimeOffset _catalogAt;

    public async Task<OsintSettings> GetSettingsAsync(CancellationToken ct) => await settingsStore.GetAsync<OsintSettings>(OsintSettings.Key, ct) ?? new OsintSettings();

    public async Task<OsintSettings> UpdateSettingsAsync(Guid adminId, SettingsBody body, CancellationToken ct)
    {
        var s = await GetSettingsAsync(ct);
        s.Enabled = body.Enabled ?? s.Enabled;
        s.RetentionDays = InRange(body.RetentionDays ?? s.RetentionDays, 1, 365, "retentionDays");
        s.ScansPerDay = InRange(body.ScansPerDay ?? s.ScansPerDay, 1, 1000, "scansPerDay");
        s.MaxConcurrentScans = InRange(body.MaxConcurrentScans ?? s.MaxConcurrentScans, 1, 10, "maxConcurrentScans");
        s.MaxScanMinutes = InRange(body.MaxScanMinutes ?? s.MaxScanMinutes, 5, 1440, "maxScanMinutes");
        s.IncludeKeyModules = body.IncludeKeyModules ?? s.IncludeKeyModules;
        await settingsStore.SetAsync(OsintSettings.Key, s, ct);
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, adminId, "settings.update", null, null, null, JsonSerializer.Serialize(s, Json), ct));
        await db.SaveChangesAsync(ct);
        return s;
    }

    public async Task<IReadOnlyList<SpiderFootModule>> ModulesAsync(CancellationToken ct)
    {
        if (_catalog is null || time.GetUtcNow() - _catalogAt > CatalogTtl)
        {
            _catalog = [.. (await spiderFoot.ModulesAsync(ct)).Where(m => !m.Name.Contains("__", StringComparison.Ordinal) && (!options.Value.PublicDomainOnly || PublicDomainModules.Contains(m.Name)))];
            _catalogAt = time.GetUtcNow();
        }

        return _catalog;
    }

    public async Task<OsintScan> StartAsync(OsintCaller caller, StartScanBody body, CancellationToken ct)
    {
        try
        {
            return await StartCoreAsync(caller, body, ct);
        }
        catch (OsintException ex)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, caller.AccountId, "scan.refused", Clip(body.Target, 255), Clip(body.Purpose, TargetGuard.MaxPurposeLength), null, $"{ex.Status} {ex.Message}", ct));
            await db.SaveChangesAsync(ct);
            throw;
        }
    }

    public async Task<OsintScan> GetAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        return await FindAsync(scope.ServiceProvider.GetRequiredService<BrainDbContext>(), accountId, id, ct);
    }

    public async Task<IReadOnlyList<OsintScan>> ListAsync(Guid accountId, string? state, int? limit, int? offset, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var rows = db.Set<OsintScan>().OwnedBy(accountId);
        if (!string.IsNullOrEmpty(state))
        {
            rows = Enum.TryParse<OsintScanState>(state, true, out var parsed)
                ? rows.Where(s => s.State == parsed)
                : throw new OsintException(400, $"Unknown state; one of: {string.Join(", ", Enum.GetNames<OsintScanState>())}.");
        }

        return await rows.AsNoTracking().OrderByDescending(s => s.CreatedAt).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200)).ToListAsync(ct);
    }

    public async Task<OsintScan> StopAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var scan = await FindAsync(db, accountId, id, ct, track: true);
        if (scan.State is not (OsintScanState.Starting or OsintScanState.Running))
        {
            throw new OsintException(409, "The scan is not running.");
        }

        if (scan.SpiderFootId is null)
        {
            scan.State = OsintScanState.Aborted;
            scan.EndedAt = time.GetUtcNow();
        }
        else
        {
            await spiderFoot.StopAsync(scan.SpiderFootId, ct);
            scan.State = OsintScanState.Stopping;
        }

        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, accountId, "scan.stop", scan.Target, scan.Purpose, scan.Id, null, ct));
        await db.SaveChangesAsync(ct);
        return scan;
    }

    /// <summary>Deletes a scan and its findings (the right to erasure). The audit entries stay.</summary>
    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var scan = await FindAsync(db, accountId, id, ct, track: true);
        await ForgetInSpiderFootAsync(scan, ct);
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, accountId, "scan.delete", scan.Target, scan.Purpose, scan.Id, $"{scan.FindingCount} findings", ct));
        await db.Set<OsintFinding>().IgnoreQueryFilters().Where(f => f.ScanId == id).ExecuteDeleteAsync(ct);
        db.Remove(scan);
        await db.SaveChangesAsync(ct);
    }

    public async Task<ResultsDto> ResultsAsync(Guid accountId, Guid id, string? type, int? limit, int? offset, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var scan = await FindAsync(db, accountId, id, ct);
        var rows = db.Set<OsintFinding>().OwnedBy(accountId).Where(f => f.ScanId == id);
        if (!string.IsNullOrEmpty(type))
        {
            rows = rows.Where(f => f.Type == type);
        }

        var total = await rows.CountAsync(ct);
        var page = await rows.AsNoTracking().OrderBy(f => f.Type).ThenBy(f => f.Data).ThenBy(f => f.Id)
            .Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 100, 1, 1000)).ToListAsync(ct);
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, accountId, "results.read", scan.Target, scan.Purpose, scan.Id, $"type={type ?? "*"} offset={offset ?? 0} limit={limit ?? 100}", ct));
        await db.SaveChangesAsync(ct);
        return new ResultsDto(total, [.. page.Select(OsintViews.ToDto)]);
    }

    /// <summary>The scan and all its findings, for an export.</summary>
    public async Task<(OsintScan Scan, IReadOnlyList<OsintFinding> Findings)> ExportAsync(Guid accountId, Guid id, string format, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var scan = await FindAsync(db, accountId, id, ct);
        var findings = await db.Set<OsintFinding>().OwnedBy(accountId).Where(f => f.ScanId == id).AsNoTracking().OrderBy(f => f.Type).ThenBy(f => f.Data).ThenBy(f => f.Id).ToListAsync(ct);
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, accountId, "results.export", scan.Target, scan.Purpose, scan.Id, $"{format}, {findings.Count} findings", ct));
        await db.SaveChangesAsync(ct);
        return (scan, findings);
    }

    public async Task<IReadOnlyList<OsintAuditEntry>> AuditAsync(Guid? accountId, string? action, int? limit, int? offset, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var rows = db.Set<OsintAuditEntry>().AsNoTracking();
        if (accountId is { } account)
        {
            rows = rows.Where(a => a.AccountId == account);
        }

        if (!string.IsNullOrEmpty(action))
        {
            rows = rows.Where(a => a.Action == action);
        }

        return await rows.OrderByDescending(a => a.At).ThenByDescending(a => a.Id).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 100, 1, 1000)).ToListAsync(ct);
    }

    /// <summary>One round of the follow-up: asks SpiderFoot about each running scan, imports the ended ones, stops the ones that run too long.</summary>
    public async Task PollAsync(CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var running = await db.Set<OsintScan>().IgnoreQueryFilters()
            .Where(s => (s.State == OsintScanState.Running || s.State == OsintScanState.Stopping) && s.SpiderFootId != null)
            .ToListAsync(ct);
        if (running.Count == 0)
        {
            return;
        }

        var settings = await GetSettingsAsync(ct);
        foreach (var scan in running)
        {
            try
            {
                await RefreshAsync(db, scan, settings, ct);
            }
            catch (OsintException ex)
            {
                log.LogWarning("OSINT scan {Scan}: SpiderFoot did not answer: {Message}", scan.Id, ex.Message);
                if (time.GetUtcNow() - (scan.StartedAt ?? scan.CreatedAt) > TimeSpan.FromMinutes(settings.MaxScanMinutes))
                {
                    await EndAsync(db, scan, OsintScanState.Failed, "Timed out and SpiderFoot did not answer.", ct);
                }
            }
        }
    }

    /// <summary>Deletes the scans (and findings) that ended more than the retention ago. The audit stays. Returns how many.</summary>
    public async Task<int> PurgeAsync(CancellationToken ct)
    {
        var settings = await GetSettingsAsync(ct);
        var cutoff = time.GetUtcNow().AddDays(-settings.RetentionDays);
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var old = await db.Set<OsintScan>().IgnoreQueryFilters()
            .Where(s => (s.State == OsintScanState.Finished || s.State == OsintScanState.Failed || s.State == OsintScanState.Aborted) && (s.EndedAt ?? s.CreatedAt) < cutoff)
            .ToListAsync(ct);
        foreach (var scan in old)
        {
            await ForgetInSpiderFootAsync(scan, ct);
            db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, scan.AccountId, "scan.purge", scan.Target, scan.Purpose, scan.Id, $"older than {settings.RetentionDays} days, {scan.FindingCount} findings", ct));
            await db.Set<OsintFinding>().IgnoreQueryFilters().Where(f => f.ScanId == scan.Id).ExecuteDeleteAsync(ct);
            db.Remove(scan);
            await db.SaveChangesAsync(ct);
        }

        return old.Count;
    }

    /// <summary>A scan that was being started when the brain stopped has no SpiderFoot scan: it failed.</summary>
    public async Task FailInterruptedAsync(CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var now = time.GetUtcNow();
        await db.Set<OsintScan>().IgnoreQueryFilters().Where(s => s.State == OsintScanState.Starting)
            .ExecuteUpdateAsync(u => u.SetProperty(s => s.State, OsintScanState.Failed).SetProperty(s => s.Error, "interrupted by restart").SetProperty(s => s.EndedAt, now), ct);
    }

    private async Task<OsintScan> StartCoreAsync(OsintCaller caller, StartScanBody body, CancellationToken ct)
    {
        var settings = await GetSettingsAsync(ct);
        if (!settings.Enabled)
        {
            throw new OsintException(403, "The OSINT module is off. An administrator must turn it on in the OSINT settings.");
        }

        var purpose = (body.Purpose ?? "").Trim();
        if (purpose.Length < TargetGuard.MinPurposeLength || purpose.Length > TargetGuard.MaxPurposeLength)
        {
            throw new OsintException(400, $"The purpose is required: say why you analyse this target ({TargetGuard.MinPurposeLength} to {TargetGuard.MaxPurposeLength} characters).");
        }

        if (!Enum.TryParse<OsintTargetKind>(body.Kind, true, out var kind) || !Enum.IsDefined(kind))
        {
            throw new OsintException(400, $"The target kind is required, one of: {string.Join(", ", Enum.GetNames<OsintTargetKind>())}.");
        }

        var mode = OsintMode.Passive;
        if (!string.IsNullOrWhiteSpace(body.Mode) && (!Enum.TryParse(body.Mode, true, out mode) || !Enum.IsDefined(mode)))
        {
            throw new OsintException(400, "The mode is passive or active.");
        }

        if (options.Value.PublicDomainOnly && (mode != OsintMode.Passive || kind != OsintTargetKind.Domain))
        {
            throw new OsintException(403, "This service accepts only passive checks of public domains.");
        }

        if (mode == OsintMode.Active && caller.Role != AccountRole.Admin)
        {
            throw new OsintException(403, "Active scans are reserved to administrators.");
        }

        var person = TargetGuard.IsPerson(kind);
        if (person)
        {
            if (caller.Role != AccountRole.Admin)
            {
                throw new OsintException(403, "Targets that are natural persons (e-mail address, username, name, phone number) are reserved to administrators.");
            }

            if (mode != OsintMode.Passive)
            {
                throw new OsintException(400, "A natural person can only be the target of a passive scan.");
            }

            if (body.Acknowledged != true)
            {
                throw new OsintException(400, "A natural person as a target needs acknowledged=true: you declare a legitimate purpose and that the applicable law is respected.");
            }
        }

        var target = TargetGuard.Normalize(kind, body.Target, mode);
        if (mode == OsintMode.Active && kind == OsintTargetKind.Domain && (await resolver.ResolveAsync(target, ct)).Any(a => !TargetGuard.IsPublic(a)))
        {
            throw new OsintException(400, "The domain resolves to a private, loopback or reserved address: an active scan would reach the internal network.");
        }

        var modules = Choose(await ModulesAsync(ct), mode, settings, body.Modules);
        var now = time.GetUtcNow();
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var today = await db.Set<OsintAuditEntry>().CountAsync(a => a.AccountId == caller.AccountId && a.Action == "scan.start" && a.At >= now.AddHours(-24), ct);
        if (today >= settings.ScansPerDay)
        {
            throw new OsintException(429, $"Limit reached: {settings.ScansPerDay} scans per 24 hours and per account.");
        }

        var busy = await db.Set<OsintScan>().IgnoreQueryFilters().CountAsync(s => s.State == OsintScanState.Starting || s.State == OsintScanState.Running || s.State == OsintScanState.Stopping, ct);
        if (busy >= settings.MaxConcurrentScans)
        {
            throw new OsintException(429, $"{busy} scans are already running (limit {settings.MaxConcurrentScans}): try again later.");
        }

        var scan = new OsintScan
        {
            AccountId = caller.AccountId,
            Target = target,
            Kind = kind,
            Purpose = purpose,
            Mode = mode,
            AcknowledgedAt = person ? now : null,
            ModulesJson = JsonSerializer.Serialize(modules, Json),
            State = OsintScanState.Starting,
            CreatedAt = now,
        };
        db.Add(scan);
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, caller.AccountId, "scan.start", target, purpose, scan.Id, $"{kind} {mode} {modules.Count} modules{(person ? ", natural person, acknowledged" : "")}", ct));
        await db.SaveChangesAsync(ct);

        try
        {
            scan.SpiderFootId = await spiderFoot.StartAsync($"serveur-ia {scan.Id:N}", TargetGuard.SpiderFootTarget(kind, target), modules, ct);
            scan.State = OsintScanState.Running;
            scan.StartedAt = time.GetUtcNow();
        }
        catch (OsintException ex)
        {
            scan.State = OsintScanState.Failed;
            scan.Error = ex.Message;
            scan.EndedAt = time.GetUtcNow();
            db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, caller.AccountId, "scan.failed", target, purpose, scan.Id, ex.Message, ct));
        }

        await db.SaveChangesAsync(ct);
        return scan;
    }

    private static List<string> Choose(IReadOnlyList<SpiderFootModule> catalog, OsintMode mode, OsintSettings settings, List<string>? requested)
    {
        var allowed = catalog.Where(m => !m.Unavailable && (mode == OsintMode.Active || m.Passive) && (settings.IncludeKeyModules || !m.NeedsKey)).Select(m => m.Name).ToList();
        if (requested is not { Count: > 0 })
        {
            return allowed.Count > 0 ? allowed : throw new OsintException(503, "SpiderFoot has no module available for this mode.");
        }

        var unknown = requested.Where(m => !allowed.Contains(m)).ToList();
        return unknown.Count > 0
            ? throw new OsintException(400, $"Modules not available in {mode.ToString().ToLowerInvariant()} mode: {string.Join(", ", unknown)}.")
            : [.. requested.Distinct()];
    }

    private async Task RefreshAsync(BrainDbContext db, OsintScan scan, OsintSettings settings, CancellationToken ct)
    {
        var status = await spiderFoot.StatusAsync(scan.SpiderFootId!, ct);
        if (status is null)
        {
            await EndAsync(db, scan, OsintScanState.Failed, "SpiderFoot no longer knows this scan.", ct);
            return;
        }

        if (!status.Ended)
        {
            if (scan.State == OsintScanState.Running && time.GetUtcNow() - (scan.StartedAt ?? scan.CreatedAt) > TimeSpan.FromMinutes(settings.MaxScanMinutes))
            {
                await spiderFoot.StopAsync(scan.SpiderFootId!, ct);
                scan.State = OsintScanState.Stopping;
                scan.Error = $"Stopped: longer than {settings.MaxScanMinutes} minutes.";
                db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, scan.AccountId, "scan.timeout", scan.Target, scan.Purpose, scan.Id, scan.Error, ct));
                await db.SaveChangesAsync(ct);
            }

            return;
        }

        if (status.Status == "ERROR-FAILED")
        {
            await EndAsync(db, scan, OsintScanState.Failed, "SpiderFoot reported ERROR-FAILED.", ct);
            return;
        }

        var seen = new HashSet<(string, string, string)>();
        var findings = new List<OsintFinding>();
        foreach (var e in await spiderFoot.EventsAsync(scan.SpiderFootId!, ct))
        {
            if (e.Type == "ROOT" || findings.Count >= MaxFindingsPerScan || !seen.Add((e.Type, e.Data, e.Module)))
            {
                continue;
            }

            findings.Add(new OsintFinding
            {
                AccountId = scan.AccountId,
                ScanId = scan.Id,
                Type = e.Type,
                Data = SecretTypes.Contains(e.Type) ? "[redacted]" : Clip(e.Data, MaxDataLength)!,
                Source = Clip(e.Source, MaxDataLength)!,
                Module = e.Module,
                Confidence = e.Confidence,
                Risk = e.Risk,
                FirstSeen = e.At,
            });
        }

        db.Set<OsintFinding>().AddRange(findings);
        scan.FindingCount = findings.Count;
        scan.SummaryJson = JsonSerializer.Serialize(findings.GroupBy(f => f.Type).OrderBy(g => g.Key, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.Count()), Json);
        await EndAsync(db, scan, status.Status == "ABORTED" ? OsintScanState.Aborted : OsintScanState.Finished, scan.Error, ct);
        await ForgetInSpiderFootAsync(scan, ct);
    }

    private async Task EndAsync(BrainDbContext db, OsintScan scan, OsintScanState state, string? error, CancellationToken ct)
    {
        scan.State = state;
        scan.Error = error;
        scan.EndedAt = time.GetUtcNow();
        db.Set<OsintAuditEntry>().Add(await NewAuditAsync(db, scan.AccountId, "scan." + state.ToString().ToLowerInvariant(), scan.Target, scan.Purpose, scan.Id, $"{scan.FindingCount} findings{(error is null ? "" : ", " + error)}", ct));
        await db.SaveChangesAsync(ct);
    }

    /// <summary>The findings live in the brain database only (one copy, one retention): SpiderFoot forgets the scan. Best effort.</summary>
    private async Task ForgetInSpiderFootAsync(OsintScan scan, CancellationToken ct)
    {
        if (scan.SpiderFootId is null)
        {
            return;
        }

        try
        {
            if (scan.State is OsintScanState.Starting or OsintScanState.Running)
            {
                await spiderFoot.StopAsync(scan.SpiderFootId, ct);
            }

            await spiderFoot.DeleteAsync(scan.SpiderFootId, ct);
        }
        catch (OsintException ex)
        {
            log.LogWarning("OSINT scan {Scan}: SpiderFoot could not delete its copy: {Message}", scan.Id, ex.Message);
        }
    }

    private static async Task<OsintScan> FindAsync(BrainDbContext db, Guid accountId, Guid id, CancellationToken ct, bool track = false)
    {
        var rows = db.Set<OsintScan>().OwnedBy(accountId);
        return await (track ? rows : rows.AsNoTracking()).FirstOrDefaultAsync(s => s.Id == id, ct) ?? throw new OsintException(404, "Scan not found.");
    }

    private async Task<OsintAuditEntry> NewAuditAsync(BrainDbContext db, Guid? accountId, string action, string? target, string? purpose, Guid? scanId, string? detail, CancellationToken ct) =>
        new()
        {
            At = time.GetUtcNow(),
            AccountId = accountId,
            AccountName = accountId is { } id ? await db.Accounts.AsNoTracking().Where(a => a.Id == id).Select(a => a.UserName).FirstOrDefaultAsync(ct) : null,
            Action = action,
            Target = target,
            Purpose = purpose,
            ScanId = scanId,
            Detail = Clip(detail, 1000),
        };

    private static int InRange(int value, int min, int max, string name) =>
        value >= min && value <= max ? value : throw new OsintException(400, $"{name} must be between {min} and {max}.");

    private static string? Clip(string? text, int max) => text is null || text.Length <= max ? text : text[..max];

    /// <summary>CSV (RFC 4180). A cell that a spreadsheet would run as a formula gets a leading apostrophe.</summary>
    public static string ToCsv(IEnumerable<OsintFinding> findings)
    {
        var csv = new StringBuilder("type,data,source,module,confidence,risk,firstSeen\r\n");
        foreach (var f in findings)
        {
            csv.Append(string.Join(',', new[] { f.Type, f.Data, f.Source, f.Module, f.Confidence.ToString(CultureInfo.InvariantCulture), f.Risk.ToString(CultureInfo.InvariantCulture), f.FirstSeen.ToString("o", CultureInfo.InvariantCulture) }.Select(Cell))).Append("\r\n");
        }

        return csv.ToString();
    }

    private static string Cell(string value)
    {
        if (value.Length > 0 && value[0] is '=' or '+' or '-' or '@' or '\t' or '\r')
        {
            value = "'" + value;
        }

        return value.AsSpan().IndexOfAny(",\"\r\n") >= 0 ? "\"" + value.Replace("\"", "\"\"", StringComparison.Ordinal) + "\"" : value;
    }
}
