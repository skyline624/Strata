# OSINT (SpiderFoot)

The OSINT module scans a public target (a domain, an IP address, a network block, an AS number) with [SpiderFoot](https://github.com/smicallef/spiderfoot)
and keeps the findings for you. It is **off until an administrator turns it on**, and it never runs for a console user who is not an
administrator. The design and every guardrail are in [docs/modules/osint.md](../modules/osint.md).

## Turn it on

1. Start the companion: `docker compose --profile osint up -d --build spiderfoot` (in `deploy/`). It has no published port: only
   serveur-ia reaches it.
2. As an administrator, `PUT /api/osint/settings` with `{ "enabled": true }` (retention 30 days, 10 scans a day per account and 2 at
   once by default; all adjustable).
3. Create an API key with the `osint` scope (and `mcp` for the tools). Only an administrator can create one.

## Rules you will meet

- Every scan needs a **purpose** (why you analyse this target). It is stored with the scan and in an audit log nobody can edit.
- **Private or internal targets are refused** (10.x, 192.168.x, 127.x, `localhost`, `.local`, `.internal`...).
- Scans are **passive** by default: SpiderFoot asks third parties, not the target. Active scans are for administrators.
- **Natural persons** (an e-mail address, a username, a name, a phone number) are only for administrators, only passive, and the request
  must say `"acknowledged": true`: you declare a legitimate purpose and that the law (the GDPR in France) is respected.
- Results are yours alone. Scans and findings are deleted after the retention period; delete them earlier with `DELETE /api/osint/scans/{id}`.
  The audit entry (who, when, target, purpose) stays.

## Example

```
POST /api/osint/scans
{ "target": "example.org", "kind": "domain", "purpose": "Check the exposure of my own domain" }
-> 202 { "id": "...", "state": "Running", ... }

GET /api/osint/scans/{id}            (until "state" is "Finished")
GET /api/osint/scans/{id}/results?type=INTERNET_NAME
GET /api/osint/scans/{id}/export?format=csv
```

The MCP tools `osint_start_scan`, `osint_scan_status`, `osint_scan_results`, `osint_list_scans`, `osint_delete_scan` and
`osint_list_modules` do the same for an agent.

## Licences and keys

SpiderFoot is MIT (copyright 2022 Steve Micallef). The image is built from the pinned source, see `deploy/osint`. About a third of its
modules need an API key from another service (Shodan, Hunter, VirusTotal...): those keys and those services' terms are yours; none is
included. Do not use the module for anything you would not be allowed to do by hand.
