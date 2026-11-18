#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using Microsoft.AspNetCore.Authorization;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Modules.Osint;

namespace ServeurIa.Brain.Mcp;

public sealed record OsintScanList(IReadOnlyList<ScanDto> Scans);

public sealed record OsintModuleList(IReadOnlyList<ModuleDto> Modules);

public sealed record OsintDeleted(Guid Id, bool Deleted);

/// <summary>OSINT scans (SpiderFoot). Same service and same guardrails as <c>/api/osint</c>: a natural person is a target only for an administrator, with an acknowledgement.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Osint)]
public sealed class OsintTools(OsintService osint, ICurrentAccount current)
{
    private const int MaxDataInTools = 500;

    private OsintCaller Caller => new(current.AccountId!.Value, current.Role ?? AccountRole.User);

    [McpServerTool(Name = "osint_start_scan", Title = "Start an OSINT scan", Destructive = false, OpenWorld = true, UseStructuredContent = true)]
    [Description("Start a passive OSINT scan of a public target with SpiderFoot. It returns at once; poll osint_scan_status, then read osint_scan_results. A purpose is required and is recorded in an audit log that cannot be edited. Private, loopback and internal targets are refused. The module must be turned on by an administrator. Natural persons (kind email, username, personName, phone) are only for administrator accounts, passive mode, with acknowledged=true.")]
    public Task<ScanDto> StartScan(
        [Description("The target: a domain (example.org), an IP address, a network block (203.0.114.0/24), an AS number, or, for a natural person, an e-mail address, a username, a full name or a phone number (+33...).")] string target,
        [Description("domain, ip, netblock, asn, email, username, personName or phone.")] string kind,
        [Description("Why you analyse this target, 10 to 500 characters. Required.")] string purpose,
        [Description("'passive' (default) or 'active' (administrators only, never for a person).")] string? mode = null,
        [Description("Natural persons only: true declares a legitimate purpose and that the applicable law is respected.")] bool? acknowledged = null,
        [Description("Only these SpiderFoot modules (see osint_list_modules). Omit for all the modules of the mode.")] string[]? modules = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => OsintViews.ToDto(await osint.StartAsync(Caller, new StartScanBody(target, kind, purpose, mode, acknowledged, modules?.ToList()), ct)));

    [McpServerTool(Name = "osint_scan_status", Title = "OSINT scan status", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("The state of a scan (Starting, Running, Stopping, Finished, Failed or Aborted) and, once it has ended, the number of findings per type.")]
    public Task<ScanDto> ScanStatus([Description("Id of the scan.")] Guid scan_id, CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => OsintViews.ToDto(await osint.GetAsync(current.AccountId!.Value, scan_id, ct)));

    [McpServerTool(Name = "osint_scan_results", Title = "OSINT scan results", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("The findings of an ended scan, sorted by type, paginated. Each data is cut to 500 characters, and secrets (passwords, hashes) are never stored. Reading is recorded in the audit log.")]
    public Task<ResultsDto> ScanResults(
        [Description("Id of the scan.")] Guid scan_id,
        [Description("Only this SpiderFoot event type, e.g. INTERNET_NAME or EMAILADDR.")] string? type = null,
        [Description("How many to return, 1 to 200. Default 50.")] int limit = 50,
        [Description("How many to skip. Default 0.")] int offset = 0,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var page = await osint.ResultsAsync(current.AccountId!.Value, scan_id, type, Math.Clamp(limit, 1, 200), offset, ct);
            return page with { Items = [.. page.Items.Select(f => f.Data.Length > MaxDataInTools ? f with { Data = f.Data[..MaxDataInTools] + "..." } : f)] };
        });

    [McpServerTool(Name = "osint_list_scans", Title = "List OSINT scans", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("The OSINT scans of the account, newest first. Other accounts' scans are never visible.")]
    public Task<OsintScanList> ListScans(
        [Description("Only this state: Starting, Running, Stopping, Finished, Failed or Aborted.")] string? state = null,
        [Description("How many to return, 1 to 100. Default 20.")] int limit = 20,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => new OsintScanList([.. (await osint.ListAsync(current.AccountId!.Value, state, Math.Clamp(limit, 1, 100), 0, ct)).Select(OsintViews.ToDto)]));

    [McpServerTool(Name = "osint_delete_scan", Title = "Delete an OSINT scan", Destructive = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("Delete a scan and all its findings (stops it first if it is running). The audit entries stay. It cannot be undone.")]
    public Task<OsintDeleted> DeleteScan([Description("Id of the scan.")] Guid scan_id, CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            await osint.DeleteAsync(current.AccountId!.Value, scan_id, ct);
            return new OsintDeleted(scan_id, true);
        });

    [McpServerTool(Name = "osint_list_modules", Title = "List OSINT modules", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("The SpiderFoot modules: which ones are passive (the default), which need a third-party API key, which are slow.")]
    public Task<OsintModuleList> ListModules(CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () => new OsintModuleList([.. (await osint.ModulesAsync(ct)).Select(OsintViews.ToDto)]));
}
