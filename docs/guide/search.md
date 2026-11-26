# Web search (Search module)

The Search module answers questions with sources from the web, and exposes the building blocks: raw search, clean page
text, and a research agent that reads pages and writes a cited answer with your local LLM. It runs in the Studio with two isolated native processes, SearXNG for metasearch and Playwright for JavaScript pages.

## Enable it

The console exposes research, history, raw search, a page reader and administrator settings under `/search`. Research shows the queries and page outcomes as they arrive, then the answer with numbered citations. The model and browser status are shown alongside SearXNG; an unloaded model starts on demand.

```
deploy/install.sh --search            # Windows: deploy\install-wsl.ps1 -Search
```

The installer provisions both runtimes and keeps the SearXNG secret in the deployment configuration. On Linux x86-64, it
installs SearXNG and its dependencies from the bundle included in the repository. Give the calling key the `search` scope.

## What runs where

The Studio starts both workers over private Unix sockets. SearXNG queries its configured search engines. Chromium runs in a separate Linux network namespace and reaches the Studio's filtering proxy through a dedicated Unix socket. Plain HTML and PDF requests use the Studio's guarded HTTP client. Installation, lifecycle and migration are described in [native workers](../modules/native-workers.md).

## Degraded mode

The brain does not wait for the companions. Without SearXNG, search and research report the module as degraded
(`GET /api/search/health` says why) but `fetch_page` still reads URLs you give it. Without the browser, pages that need
JavaScript come back with the little text they have. Leave the native workers disabled and the three `SERVEURIA_SEARCH__*` URLs empty
to run without the module's companions.

If `SERVEURIA_SEARCH__TORPROXYURL` is set and the proxy does not answer, the module is reported `degraded` as well: SearXNG's
engines and every `.onion` address go through the proxy, and without it they are unreachable. The health document says why.

## Settings

Administrators read and change them with `GET/PUT /api/search/settings` (and in the console): obey `robots.txt` (on by
default; also applied to `fetch_page`), requests per minute per key, the pause between two requests to one site, how long
researches are kept (0 keeps them), and whether the browser is used. SearXNG's own engine list is in
`deploy/searxng/settings.yml`. Apply changes through the [native module installer](../modules/native-workers.md).

## Optional local YaCy index

Use `deploy/install.sh --yacy` to install the native Search workers and enable YaCy. The brain starts YaCy alongside
SearXNG and Playwright. SearXNG requests the local index directly on the host loopback. The existing Tor routing for the
other SearXNG engines is independent of the YaCy connection. The Web source in Search and MCP includes YaCy results.

The index is stored in `$SERVEURIA_HOME/module-runtimes/state/yacy`. YaCy starts in local mode without peer-to-peer
index sharing. Access its administration page over an SSH tunnel to the host's `127.0.0.1:18090` to start a crawl or
import an existing index. YaCy fetches the pages it indexes directly unless its crawler is configured with a proxy.

## Tor and .onion addresses

Set `SERVEURIA_SEARCH__TORPROXYURL` to a SOCKS5 address reachable by the Studio container, for example
`socks5h://tor.internal:9050`. The loopback address `127.0.0.1` reaches the container itself on a
Docker bridge network. The installer keeps the setting in `.env`, adds an `outgoing:` block to SearXNG's settings and
passes the URL to the brain through Compose. If the host and the container reach Tor through different addresses, set
`SERVEURIA_SEARCH__SEARXNGTORPROXYURL` to the host's SOCKS5 URL, for example `socks5h://127.0.0.1:9050`. SearXNG uses that
override for engine queries. The brain uses `SERVEURIA_SEARCH__TORPROXYURL` to read `.onion` pages and reports proxy
connectivity in `/api/search/health`. The installer gives SearXNG an extra ten seconds for the proxy.

When the host's `tor@default.service` listens on a Docker bridge IPv4 address, install the startup rule on that host:

```bash
sudo bash deploy/install-tor-boot.sh 192.168.16.1
```

Use the bridge address configured in Tor's `SocksPort`. The rule starts Docker first and waits until the address
exists before launching Tor. It takes effect on the next service start.

Both direct reads and research accept `onion://` and translate it to `http://` before opening a SOCKS5 tunnel. The reader
keeps the size, time and content-type limits. It refuses a redirect to a destination outside `.onion`, including the
public Web, so that a read started through Tor cannot continue over a direct connection. For `.onion` pages the reader
uses the downloaded content and skips browser rendering, robots.txt and the per-host pause. A read requires a configured proxy.

### Searching the Tor network

SearXNG keeps Ahmia's index of the Tor network as the `ahmia` engine. It only answers when a query names it — pass the
`onion` category to `POST /api/search/query`, the `onion` source to a research, or `categories: ["onion"]` to the
`web_search` MCP tool. Ahmia can return both `.onion` and public-Web addresses. The reader fetches `.onion` pages through
the Tor proxy. When Tor is unavailable, Ahmia cannot reach its source.

A research round ranks up to 100 unique candidates across the selected categories. Each SearXNG response can supply
up to 100 results for public categories or an Onion-only search. When both are selected, a separate Ahmia request
contributes up to 15 results per response and up to 20 of its candidates are protected in the combined pool. The
module can request up to three result pages when the pool falls short and pagination adds results. The local model
ranks candidates by title and snippet before reading.

Speed runs one round, reads up to 8 pages, and selects up to 4 sources. Balanced is the default and runs up to two rounds, reads up to
16 pages, and selects up to 8 sources. Quality runs up to three rounds, reads up to 24 pages, and selects up to 12
sources. In later rounds, earlier passages help the model propose new queries or stop the search. Reading limits
apply across all rounds, and the final selection compares content from every successfully read page. The MCP
`research` tool follows this workflow. The raw MCP `web_search` tool returns SearXNG's ranked results.

The module also enforces Ahmia's public blocklist: the addresses Ahmia bans (child sexual abuse material) are refused,
and no `.onion` result is shown or fetched until the blocklist itself has been verified at startup and every 24 hours
after. If the blocklist source is unreachable, `.onion` addresses are refused until it loads again — the filter is
mandatory, and the only way out is to point `SERVEURIA_SEARCH__ONIONBLOCKLISTURL` at another copy of the hashlist, or
to set it empty and disable the filter entirely (both deliberate choices of the administrator).

SearXNG reports what it did alongside the results — `number_of_results`, `query_duration`, `corrections` and `suggestions` —
which the raw search and the console display (total found, the engine's own time, a suggested correction and re-run suggestions).

## API and MCP

- `POST /api/search/query` (raw results), `POST /api/search/fetch` (clean page text), `POST /api/search/research` (starts a
  research, 202 with a task), `GET /api/search/research[/{id}]` (list, read), `DELETE /api/search/research/{id}`,
  `GET /api/search/health` (the model, the browser, the Tor proxy — `tor.configured` is false when no proxy is configured — and the
  recent unresponsive engines).
- The raw query answer carries the engines' own structured feedback in `meta` (`numberOfResults`, `queryDurationMs`,
  `corrections`, `suggestions`; every field may be absent); the `web_search` MCP tool passes it through.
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
- **Browser egress.** The browser's private network namespace has only loopback. Its proxy forwards over a Unix socket to the Studio, which resolves names and checks destination addresses. The browser runs under its own unprivileged account with memory and process limits.
- **robots.txt** is respected by default; requests carry an identifiable User-Agent and are rate limited per host.
- **Prompt injection.** Page text is data, tagged as such, and the research agent only has read-only tools. Citations
  `[n]` are checked by code: an unknown reference is removed and a paragraph without a source is flagged.
- **Privacy.** The account identity is never sent to the search engines, SearXNG logs no queries, and researches are
  private to the account that made them, with a retention setting. When `SERVEURIA_SEARCH__TORPROXYURL` is set, engine
  requests and `.onion` fetches both go through the Tor proxy: the sites you reach see a Tor exit, and the .onion service
  is known only to Tor. The .onion address itself is a public key — no name, no account — and the fetched page carries the
  same User-Agent as any other page. The Tor network is only searched through the mandatory blocklist described above:
  the addresses Ahmia bans, and every .onion address while the blocklist cannot be verified, are refused.
- The SearXNG secret key is generated at install and lives only in `.env` (`chmod 600`).
