# OSINT module — SpiderFoot scans, guardrails and the contract for the web

Module id `osint`, API key scope `osint`, routes `/api/osint/...`, OpenAPI tag `Osint`, folder `modules/osint/ServeurIa.Modules.Osint`,
MCP tools `osint_*` (`src/ServeurIa.Brain/Mcp/OsintTools.cs`). Companion service: SpiderFoot 4.0.0 (`deploy/osint`, compose profile `osint`).

Decided 2026-11-17 by the product owner: built now, and the targets **may be natural persons** (names, usernames, e-mail addresses,
phone numbers), with the guardrails below. The analysis of the old stack (nothing to migrate: SpiderFoot was driven by the Hermes agent
through its command line, one evening, with no stored scan and no third-party key) is in the project notes.

## Decisions

- **SpiderFoot is a companion container, driven over its HTTP JSON API.** Nothing is rewritten in C#. The brain never talks to the
  web for OSINT: SpiderFoot does, and the brain only talks to SpiderFoot. (The shared `SafeFetcher` of the Search module is not used.)
- **Direct API, no shim.** The previous setup used `sf.py` through `docker exec` because "the web API has CSRF". Checked in the 4.0.0
  source: the CSRF token (`token`) only guards the settings pages (`/savesettings`, `/savesettingsraw`). The scan endpoints take none:
  `/startscan` (POST, with `Accept: application/json` it answers `["SUCCESS", id]`), `/scanstatus`, `/scaneventresults`, `/stopscan`,
  `/scandelete`. They were run against the image built here (see **Smoke test**). A command-line wrapper would add a process and an
  image layer for nothing.
- **The brain chooses the modules.** SpiderFoot's `/modules` returns names only, and its use-case filter is case-sensitive (a request
  for `passive` matches nothing, the groups are written `Passive`). The image therefore carries `spiderfoot/static/modules-meta.json`
  (written at build time by `deploy/osint/dump-modules.py`: name, description, use cases, flags, categories), which SpiderFoot serves at
  `/static/modules-meta.json`. A **passive** scan runs the modules of the "passive" use case that are not flagged `invasive`, `tool` or
  `tor`, and (unless the admin setting `includeKeyModules` is on) not `apikey`: about 120 of the 233 modules. An **active** scan runs
  everything but `tool` and `tor` (the two storage modules, `sfp__stor_*`, are never offered; SpiderFoot adds its own). The scan is started with that explicit `modulelist`.
- **One copy of the data.** When a scan ends the brain copies its events into its own database and tells SpiderFoot to delete the scan
  (`/scandelete`). The retention, the purge, the owner filter and the right to erasure therefore apply to one place.
- **Off by default, never implicit.** `settings.enabled` is false until an administrator turns it on. A console user passes the `osint`
  scope only with the admin role (there is no per-user grant); a key needs the scope in its list, and only an administrator can create a
  key with it (like `admin`). The `osint` scope is not part of any default set.

## Targets

`kind` is required: `domain`, `ip`, `netblock`, `asn`, `email`, `username`, `personName`, `phone`. (SpiderFoot has no "organisation"
seed type: an organisation is explored through its domain, network blocks or AS number.) The target is trimmed and normalised (lower
case, no trailing dot, IDN to punycode, `AS64496` to `64496`); SpiderFoot receives person names and usernames in double quotes, as it
requires.

Refused with 400, whatever the account: a private, loopback, link-local, CGNAT, multicast, documentation, reserved or NAT64 address
(IPv4-mapped IPv6 included); a network block that contains any of these, is larger than /20 (/24 for an active scan; /48 for IPv6),
or is not written `address/length`; a private, documentation or reserved AS number; a name with no dot, `localhost`, or a name under
`.local .localdomain .internal .intranet .lan .home .corp .private .test .invalid .example .onion .arpa`; a name that is an IP address.
For an **active** scan of a domain the brain also resolves the name and refuses it if any address is not public (the host would
otherwise be a way into the internal network).

## Guardrails

1. **Purpose** (10 to 500 characters, free text) is required for every scan, recorded with it and in the audit.
2. **Natural persons** (`email`, `username`, `personName`, `phone`): only an account with the **Admin role** (and, for a key, the `osint`
   scope), only in **passive** mode, and only with `"acknowledged": true` in the request, the declaration of a legitimate purpose and
   of respect for the applicable law. The date of the declaration is kept on the scan. There is no "look up a person by name" shortcut:
   the same request, the same checks.
3. **Active mode** (touches the target: port scan and the like) is reserved to administrators and never applies to persons.
4. **Quotas** (admin settings): scans per account per 24 hours (default 10, counted on the audit so deleting scans does not give the
   quota back), scans running at once (default 2), longest scan (default 120 minutes, then it is stopped).
5. **Retention**: a finished, failed or aborted scan and its findings are deleted after `retentionDays` (default 30, 1 to 365) by a purge
   that runs every hour. The audit is not purged.
6. **Isolation**: scans and findings are `IAccountOwned`; an account (an administrator too) never sees another account's scans or results
   (404). Only the audit is shared among administrators.
7. **Audit**, append only, see below.
8. **Secrets are never stored**: findings of type `PASSWORD_COMPROMISED` and `HASH_COMPROMISED` keep their type and source but their
   data is replaced by `[redacted]`. The MCP tools cut each finding to 500 characters. CSV export neutralises spreadsheet formulas.
9. **No third-party key in the repository or the image.** `includeKeyModules` is off. The keys of the 82 modules that need one belong to
   the user (below).

## Audit

`osint_Audit`: when, account id and name at that time, action, target, purpose, scan id, detail. Written for `scan.start`,
`scan.refused` (with the reason and the status, for any refusal, a missing purpose or a private target included), `scan.failed`,
`scan.finished`, `scan.aborted`, `scan.timeout`, `scan.stop`, `scan.delete`, `scan.purge`, `results.read`, `results.export` and
`settings.update`. Append only: the API has no route that changes or deletes an entry, and SQLite triggers (`Osint` migration) abort
any `UPDATE` or `DELETE` on the table, so even a bug or a stray query cannot. It is not linked to the account or the scan, so it
outlives both. It records the targets, **natural persons' included**: that is its purpose, and it is why it is readable by
administrators only (`GET /api/osint/audit`). Erasing a person's trace there is a deliberate database operation (drop the triggers,
document it), not an API call.

## Entities

Tables `osint_Scans`, `osint_Findings`, `osint_Audit`, migration `Osint`.

- `OsintScan` (`IAccountOwned`): `Target`, `Kind`, `Purpose`, `Mode`, `AcknowledgedAt`, `ModulesJson`, `State`
  (`Starting`, `Running`, `Stopping`, `Finished`, `Failed`, `Aborted`), `SpiderFootId`, `Error`, `CreatedAt`, `StartedAt`, `EndedAt`,
  `FindingCount`, `SummaryJson` (count per type).
- `OsintFinding` (`IAccountOwned`): `ScanId`, `Type` (SpiderFoot event type), `Data`, `Source`, `Module`, `Confidence`, `Risk`,
  `FirstSeen`. At most 20 000 per scan, a same type, data and module kept once, the root event dropped, text un-escaped (SpiderFoot
  HTML-escapes it).
- `OsintAuditEntry`: above. Settings are stored under the key `osint.settings` (`GET/PUT /api/osint/settings`).

A scan that was being started when the brain stopped becomes `Failed` ("interrupted by restart"); a running scan is followed again
(SpiderFoot keeps its scans in its volume). A scan SpiderFoot no longer knows becomes `Failed`.

## API

Access: a console user (cookie, `X-CSRF` for writes) with the admin role, or a key with the `osint` scope (`mcp` too for the tools). The
settings and audit routes also need the `admin` scope. Errors are ProblemDetails: 400 bad input or a refused target, 403 module off, a
person or an active scan without the rights, 404 unknown scan (or another account's), 409 not running, 429 a quota, 502/503 SpiderFoot
unreachable or not configured. JSON in camelCase, enums as strings.

| Route | |
|---|---|
| `GET /api/osint/modules` | `[{ name, description, passive, active, needsKey, slow, categories }]`, from the image |
| `POST /api/osint/scans` | `{ target, kind, purpose, mode?, acknowledged?, modules? }` → 202 `ScanDto` (`Failed` with `error` if SpiderFoot refused it) |
| `GET /api/osint/scans?state&limit&offset` | the account's scans, newest first |
| `GET /api/osint/scans/{id}` | `{ id, target, kind, purpose, mode, naturalPerson, acknowledgedAt, modules[], state, error, createdAt, startedAt, endedAt, findingCount, summary{type:count} }` |
| `POST /api/osint/scans/{id}/stop` | 202; 409 if not running |
| `DELETE /api/osint/scans/{id}` | 204; stops it first if running; findings go with it; the audit stays |
| `GET /api/osint/scans/{id}/results?type&limit&offset` | `{ total, items[{ id, type, data, source, module, confidence, risk, firstSeen }] }` |
| `GET /api/osint/scans/{id}/export?format=json\|csv` | file download |
| `GET/PUT /api/osint/settings` (admin) | `{ enabled, retentionDays, scansPerDay, maxConcurrentScans, maxScanMinutes, includeKeyModules }`; `PUT` takes any of them |
| `GET /api/osint/audit?accountId&action&limit&offset` (admin) | newest first |

MCP tools (scope `mcp` and `osint`; hidden from other keys): `osint_start_scan` (`target`, `kind`, `purpose`, `mode`, `acknowledged`,
`modules`), `osint_scan_status`, `osint_scan_results` (`scan_id`, `type`, `limit` up to 200, `offset`), `osint_list_scans`,
`osint_delete_scan`, `osint_list_modules`. They call the same service, so they cannot be looser than the API.

## Deploy

`deploy/compose.yaml`: service `spiderfoot` in profile `osint` (`docker compose --profile osint up -d`), image built from
`deploy/osint/Dockerfile` (`docker compose --profile osint build spiderfoot`), no published port, only on the `osint` network that the
brain also joins, `cap_drop: ALL`, `no-new-privileges`, read-only root, 2 GB, 1024 processes, a named volume for its database and cache.
The brain reads `SERVEURIA_Osint__SpiderFootUrl` (`http://spiderfoot:5001`). Without the profile the module answers 502 "SpiderFoot is
unreachable" and nothing else is affected.

The image pins the source: tag `v4.0` (SpiderFoot 4.0.0, commit `b9c345de`), archive SHA-256
`8b5dac6b846ae854f85243839e3a16c7412cdfbb87b2c3689829a5e40d3ccf4e`, checked at build. Base `python:3.12-slim-bookworm` (the upstream image is
Alpine 3.12 and Python 3.8, both end of life). `deploy/osint/requirements.txt` replaces upstream's 2021 pins that do not build on Python 3.12
(lxml, PyYAML, networkx...). Upstream is dormant (last commit November 2023): the pin is a frozen code base, with no fixes for modules
that third-party API changes have broken. Rebuild and re-run the smoke test before changing any pin.

### Outbound traffic — deferred

SpiderFoot reaches the Internet directly from its container: **no logging egress proxy yet**. A proxy would only see HTTP(S): SpiderFoot's
DNS lookups, WHOIS, raw sockets and port scans do not use the proxy setting, so an internal-only network behind a proxy would break the
passive DNS modules. The audit (who asked for what) is complete; what SpiderFoot then sends where is not logged. Next step: a dedicated
network with a firewall rule logging new outbound connections of the container (and refusing the private ranges, the same list as
`TargetGuard`), or a transparent proxy for 80/443 plus a logging resolver. Until then the network of the host should not give this
container a route to the internal network (the compose network is a plain bridge: the host firewall decides).

### Third-party API keys

82 of the 233 modules need an API key from a service (Shodan, Hunter, VirusTotal, HIBP, SecurityTrails, Censys...). **Keys belong to the
user, with that service's own terms and quotas**; none is shipped and none is stored by serveur-ia. They go in SpiderFoot's own
configuration (its database in the `spiderfoot-data` volume), which this module does not expose: setting them is a manual step on the
host (a temporary port on `127.0.0.1`, the settings page, then remove it) and then `includeKeyModules` can be turned on. A module that
queries a breach database processes personal data: the same guardrails apply, and the data it returns is the user's responsibility under
the GDPR (below).

## Law and ethics (France, GDPR)

The module is a tool: using it lawfully is the user's responsibility, and the acknowledgement is a recorded declaration, not a check.
Analysing one's own infrastructure, an authorised bug-bounty scope or documented research is the intended use. Natural persons are
personal data: a legitimate interest to document, minimisation (passive only, short retention, results kept in one place), the right to
erasure (`DELETE`, which keeps the audit entry), no sensitive inference. A private individual who looks up someone out of curiosity is
outside what this module is for.

## Smoke test of the image (2026-11-17, no production change)

On the server, dev area: image built (`python:3.12-slim-bookworm`, 542 MB), started with `--cap-drop ALL --security-opt no-new-privileges
--read-only --tmpfs /tmp --memory 2g` on a throwaway internal docker network (no published port); `/ping` answered `["SUCCESS", "4.0.0"]`,
the health check turned healthy, `/static/modules-meta.json` listed 235 entries (the 233 modules and the two storage ones; 200 passive, 119 passive without a key), a passive scan of
`example.com` with `sfp_dnsresolve,sfp_crt` returned 45 events, `/stopscan` went through `ABORT-REQUESTED` to `ABORTED` (about 90 s), and
`/scandelete` removed the scan (`/scanstatus` then answers `[]`, `/stopscan` an error object with HTTP 200, which the client ignores).
Then container, volume and network were removed.

## Next

- Console pages (mock-up first): scans list, new scan with the purpose and, for a person, the acknowledgement text; results with type
  filter; export; admin settings and audit. Not written.
- The logging egress path above.
- A key vault for the third-party modules (a module setting pushed to SpiderFoot through `/savesettingsraw`, which needs its CSRF token).
- Crawl4AI and Qdrant (planned in `docs/plan-implementation.md`) stay deferred: no consumer yet.
