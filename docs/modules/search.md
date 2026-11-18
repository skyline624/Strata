# Search module — spec (web search and research)

Decided 2026-11-17 by the product owner. Source analysis of the old stack (Vane + SearXNG, serveur-gestion
`rechercher_web`): nothing to migrate (empty data), Vane abandoned.

## Decisions

- **Native module in the brain** (`modules/search/ServeurIa.Modules.Search`, scope `search`, already in `Scopes`),
  no gRPC engine. Vane is not reused (ADR to write: `docs/adr/0004-recherche-native-searxng-compagnon.md`,
  superseding the plan's "Vane pinned, driven as an engine").
- **SearXNG** runs from its pinned filesystem as a native worker. Its Unix socket is private to the module. The installer generates its secret and supplies the selected engines.
- **JavaScript pages** are rendered by the native Playwright worker. Its isolated network namespace reaches the Studio filtering proxy over a Unix socket. Plain HTML and PDF pages use the guarded client. See [native workers](native-workers.md).
- **Search providers**: SearXNG only in V1; an API provider (Brave etc., owner's key) may be added later behind
  `ISearchProvider`.
- No Qdrant, no embeddings in V1: passage ranking by BM25.

## Brain

- `ISearchProvider` (SearXNG JSON), `SafeFetcher` (shared, in Infrastructure): resolve then connect only to public
  IPs (block loopback, private, link-local 169.254, CGNAT 100.64/10, ULA fc00::/7, IPv4-mapped IPv6, multicast,
  metadata addresses), re-validate on every redirect (max 5), size cap, time cap, content-type allowlist
  (HTML, text, PDF, JSON), identifiable User-Agent, robots.txt respected by default (setting), per-host and per-key
  rate limits. `ImageLoader` (LLM module, currently `shortcut:` without address filter) switches to `SafeFetcher`.
- Page cleaning: HTML → readable markdown (AngleSharp + a readability port such as SmartReader), PDF text (PdfPig);
  verify licences of the NuGet packages (MIT/Apache/BSD only) and add them to `THIRD_PARTY_NOTICES.md`.
- Research agent with `ILlmClient`: extend `ILlmClient` with a tool-capable overload (tools, tool_choice) mapped to the
  existing `GenerateRequest.tools` (the contract already supports them). Loop: plan (JSON mode, reasoning off) →
  search → fetch/clean → BM25 passages → write the answer with citations `[n]` validated by code (unknown index
  removed; warning when a paragraph has no source). Language of the question by default, passed to SearXNG
  `language`. Page content is data (tagged), the agent's tools are read-only.
- Long research = task (Batch? no: Interactive priority for the LLM calls, task cancellable, progress via SSE),
  stored per account (`Research` entity: question, mode, answer, sources, state, timings), retention setting.
- Routes: `POST /api/search/query` (raw results), `POST /api/search/fetch` (clean page), `POST /api/search/research`
  (202 + task), `GET /api/search/research[/{id}]`, `DELETE`, `GET /api/search/health`, admin
  `GET/PUT /api/search/settings` (robots, rate limits, retention, enabled engines info).
- MCP tools (scope `mcp` + `search`): `web_search`, `fetch_page`, `research` (with `wait_seconds`), `get_research`,
  and the alias `rechercher_web` (old name, same arguments as the old gestion: question, mode, sources, consignes).

## Console

Pages: Recherche (question box, mode, streamed progress, answer with [n] citations and sources panel, history from the
server, "continue in chat"), Rapports (list of researches), admin settings. FR+EN. Same visual language as the
approved mock-ups. A mock-up is approved by the owner before coding the pages.

## Deploy

Compose profile `search` with the two compagnons, `docs/guide` + `licenses.md` "Services" section (SearXNG AGPL,
Playwright Apache-2.0), install scripts enable the profile on request. claude-local: replace "web search unavailable"
by the MCP tool `web_search`/`research` once deployed.
