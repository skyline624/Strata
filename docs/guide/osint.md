# OSINT (SpiderFoot)

In the Docker deployment, the OSINT console uses SpiderFoot to collect public DNS and certificate records for domains. Scans are off until an administrator enables them. The console is at `/osint` and requires the administrator role.

## Turn it on

1. Install the OSINT runtimes with `deploy/install.sh --osint`. The Studio starts the engines over private Unix sockets. For existing volumes follow the [native worker migration](../modules/native-workers.md).
2. As an administrator, `PUT /api/osint/settings` with `{ "enabled": true }` (retention 30 days, 10 scans a day per account and 2 at
   once by default; all adjustable).
3. Create an API key with the `osint` scope (and `mcp` for the tools). Only an administrator can create one.

## Rules you will meet

- Every scan needs a **purpose** (why you analyse this target). It is stored with the scan and in an audit log nobody can edit.
- **Private or internal targets are refused** (10.x, 192.168.x, 127.x, `localhost`, `.local`, `.internal`...).
- The Compose deployment accepts passive checks of public domains using the DNS and certificate modules.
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

## Archived pages

Open **OSINT → Archived pages** to save a public HTML page and find it by keyword. The brain retrieves the page through its public-address filter and respects robots.txt. Crawl4AI extracts the text offline and Qdrant indexes it for the current account. You can delete pages from the archive independently of scan retention.

The `osint-docs` Compose profile starts the two services on an internal network. Set `SERVEURIA_OSINT_EXTRACTOR_URL=http://crawl4ai:11235`, `SERVEURIA_OSINT_INDEX_URL=http://qdrant:6333` and a generated `SERVEURIA_QDRANT_KEY` in the deployment environment. The archive caps the downloaded HTML at 256 KiB, extracts text without executing JavaScript, and returns up to 20 matches per query. Back up the `osint-index` Docker volume to preserve the archive.

## Licences and keys

SpiderFoot is MIT (copyright 2022 Steve Micallef). The image is built from the pinned source, see `deploy/osint`. About a third of its
modules need an API key from another service (Shodan, Hunter, VirusTotal...): those keys and those services' terms are yours; none is
included. Do not use the module for anything you would not be allowed to do by hand.
