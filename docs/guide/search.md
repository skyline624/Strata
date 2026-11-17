# Web search (Search module)

The Search module answers questions with sources from the web, and exposes the building blocks: raw search, clean page
text, and a research agent that reads pages and writes a cited answer with your local LLM. It lives in the brain; two
optional companion containers do the parts that cannot: SearXNG (the metasearch engine) and a headless browser (pages
that need JavaScript). Spec: [../modules/search.md](../modules/search.md); decision: [ADR 0004](../adr/0004-recherche-native-searxng-compagnon.md).

## Enable it

The console exposes research, history, raw search, a page reader and administrator settings under `/search`. Research shows the queries and page outcomes as they arrive, then the answer with numbered citations. The model and browser status are shown alongside SearXNG; an unloaded model starts on demand.

```
deploy/install.sh --search            # Windows: deploy\install-wsl.ps1 -Search
```

This writes to `deploy/.env` (keeping an existing `SEARXNG_SECRET`, so a re-run does not rotate it) and starts the
companions:

```
COMPOSE_PROFILES=search
SEARXNG_SECRET=<generated, 64 hex characters>
SERVEURIA_SEARCH__SEARXNGURL=http://searxng:8080
SERVEURIA_SEARCH__BROWSERURL=ws://playwright:3000/
SERVEURIA_SEARCH__BROWSERPROXYURL=http://serveur-ia:3128
```

By hand: put the same lines in `.env` (generate the secret with `openssl rand -hex 32`) and run `docker compose up -d`.
`SERVEURIA_SEARCH__BROWSERPROXYPORT` (default 3128) is the port of the brain's proxy for the browser. The first start
builds the browser image (the Playwright base image is large) and pulls SearXNG. Then give an API key the `search` scope in the console.

## What runs where

```
                  default / search-net                      search-net
  clients  --->   serveur-ia (brain)  ------ HTTP/JSON ---> searxng  ---> Internet (its engines)
 :8443 only            |
                       |  browser-net (internal: no route out)
                       +---- ws://playwright:3000 ---> playwright (Chromium)
                       <---- http://serveur-ia:3128 --- (its only way out: the brain's filtering proxy)
                       |
                       +--- direct HTTPS fetches of plain pages and PDFs (guarded client) ---> Internet
```

Nothing is published to the host except the console port of the brain. SearXNG and the browser have no host port.

## Degraded mode

The brain does not wait for the companions. Without SearXNG, search and research report the module as degraded
(`GET /api/search/health` says why) but `fetch_page` still reads URLs you give it. Without the browser, pages that need
JavaScript come back with the little text they have. Leave the profile off and the three `SERVEURIA_SEARCH__*` URLs empty
to run without the module's companions.

## Settings

Administrators read and change them with `GET/PUT /api/search/settings` (and in the console): obey `robots.txt` (on by
default; also applied to `fetch_page`), requests per minute per key, the pause between two requests to one site, how long
researches are kept (0 keeps them), and whether the browser is used. SearXNG's own engine list is in
`deploy/searxng/settings.yml`: edit it and `docker compose restart searxng`.

## API and MCP

- `POST /api/search/query` (raw results), `POST /api/search/fetch` (clean page text), `POST /api/search/research` (starts a
  research, 202 with a task), `GET /api/search/research[/{id}]` (list, read), `DELETE /api/search/research/{id}`,
  `GET /api/search/health`.
- MCP tools (scopes `mcp` and `search`): `web_search`, `fetch_page`, `research` (with `wait_seconds`), `get_research`.
  `rechercher_web` is kept as an alias of `research` for clients of the old stack.

## What a research reports while it runs

`GET /api/search/research/{id}` (poll it, or follow the task's events) returns the research as it stands: `trace.queries`
(each search sent: text, engines that answered, result count) and `trace.pages` (each page: url, title, domain, `status`
`read|skipped_robots|blocked|too_big|timeout|error|unsupported`, whether the JavaScript browser was `rendered`, bytes,
milliseconds, and its source `index` once the sources are numbered). In the write stage `partialAnswer` holds the text written
so far; `answer` is final only when the state is `Succeeded`. Each reference carries `rendered`, `kind` (`html|pdf|text`) and
`contentType`. `GET /api/search/health` also reports the language model (`llm.model`, `llm.state`: `Ready`, `Starting`,
`NotLoaded`, `Unavailable`) and the browser state. Cancel a research with `POST /api/tasks/{taskId}/cancel` (it ends `Cancelled`).

## Limits

- SearXNG asks real search engines from your connection, and several block home addresses (CAPTCHA, "too many requests",
  access denied). The shipped list keeps the engines that answered when it was written; expect gaps and slow days. The
  result of each search lists `unresponsive_engines`. Do not expect Google-quality coverage;
  the "social media" category is thin (no Reddit).
- Research quality and speed depend on your LLM; the planning steps run without reasoning to stay fast.
- Pages behind a login, paywalled or blocked by robots.txt are not read.

## Security

- **Page fetching** goes through one guarded client: it resolves the name itself, connects only to public addresses
  (loopback, private ranges, link-local and cloud metadata, CGNAT, IPv6 unique-local, IPv4-mapped IPv6 and multicast are
  refused; checked at connect time, so DNS rebinding does not help), re-checks every redirect (5 at most), allows ports 80
  and 443, caps size and time, and accepts HTML, text, JSON and PDF only. URLs with credentials are refused.
- **Browser egress.** A browser bypasses application-level checks, so it is boxed in by the network instead: `browser-net`
  is an internal Docker network, with no route to the Internet or your LAN. The only peer the browser can reach is the
  brain, whose filtering proxy resolves names itself and applies the rules above. If the browser ignores the proxy it simply
  has no network (fail closed). The container drops all capabilities, runs as a non-root user, and has memory and process
  limits.
- **robots.txt** is respected by default; requests carry an identifiable User-Agent and are rate limited per host.
- **Prompt injection.** Page text is data, tagged as such, and the research agent only has read-only tools. Citations
  `[n]` are checked by code: an unknown reference is removed and a paragraph without a source is flagged.
- **Privacy.** The account identity is never sent to the search engines, SearXNG logs no queries, and researches are
  private to the account that made them, with a retention setting.
- The SearXNG secret key is generated at install and lives only in `.env` (`chmod 600`).
