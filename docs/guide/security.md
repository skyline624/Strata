# Security

## What is exposed

One HTTPS port (8443 in the container) serves the console, the admin API (`/api`), the OpenAI and Anthropic compatible
API (`/v1`) and MCP (`/mcp`). `compose.yaml` publishes it on `127.0.0.1` only. The plain HTTP port 8080 is for the
container health check and for a reverse proxy; it is not published unless you uncomment it.

**Exposing it to a network** (`deploy/install.sh --lan`, or `SERVEURIA_BIND=0.0.0.0`) makes the console and the API
reachable by anyone who can reach the machine. Do it only on a network you trust, behind a firewall, or behind a reverse
proxy with its own authentication. Do not put it on the open Internet as it is.

## Accounts, keys, scopes

- The first administrator is created in the wizard; there is no default password. Passwords are hashed (ASP.NET Core
  Identity); the console session is a `HttpOnly`, `SameSite=Strict` cookie with a CSRF token on every write.
- API clients use **keys**: `Authorization: Bearer <key>` or `x-api-key: <key>`. A key belongs to an account and carries
  scopes: `llm`, `audio`, `video`, `image`, `mcp`, `admin` (`search`: web search) and `osint`. `osint` is never implicit: a console user needs the admin role, a key must list it, and only an admin can create such a key ([OSINT](osint.md)). The media library (`/api/media`) and the LoRA store (`/api/loras`) are shared by `video` and `image`: a key with either scope reaches them. The secret is shown once; only a hash is stored. Give each client its own key
  and the narrowest scopes it needs; revoke a key in the console to cut it off at once.
- `admin` lets a key install engines, import models and manage accounts. Treat it like the administrator's password.
- Disabling an account ends its sessions immediately.

## TLS

With `SERVEURIA_HTTPSPORT` set (the image does), Kestrel serves TLS.

| Setting | Effect |
|---|---|
| nothing | A self-signed ECDSA certificate is created at first start in `data/tls/cert.pem` and `key.pem` (valid 825 days, renewed in the last 30). Names: `localhost`, the container host name, `127.0.0.1`, `::1` and `SERVEURIA_TLSHOSTS` |
| `SERVEURIA_TLSHOSTS=sia.lan,192.168.1.20` | Adds these names to a new self-signed certificate. Delete `data/tls` to regenerate it |
| `SERVEURIA_TLSCERTFILE`, `SERVEURIA_TLSKEYFILE` | Your certificate (PEM and key, or a `.pfx`/`.p12` without password). Mount the files into the container |

Browsers warn about a self-signed certificate. Trust `data/tls/cert.pem` on your clients, or use your own certificate.
Clients of the API can pin it (`curl --cacert cert.pem`).

### Behind a reverse proxy

Let the proxy terminate TLS and forward to the container's HTTP port 8080 (publish it on `127.0.0.1` or put the proxy on
the same Docker network). Set `SERVEURIA_FORWARDEDHEADERS=true` so that the brain trusts `X-Forwarded-For` and
`X-Forwarded-Proto` (cookies are then marked secure). Only do this when the container is reachable by the proxy alone.

Caddy:

```
sia.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

nginx: `proxy_pass http://127.0.0.1:8080;` with `proxy_set_header X-Forwarded-Proto $scheme; proxy_set_header Host $host;
proxy_buffering off; proxy_read_timeout 3600s;` (streaming responses and long requests).

## Container and files

- The container runs as uid 1000 (`sia`), not root, and holds no secret: the compose file has none. `HF_TOKEN`, if you set
  it for gated models, is an environment variable of the container: keep your `.env` private (`chmod 600`).
- Engines are processes of that user, launched by the brain with the cards they are assigned. They are not sandboxed from
  each other; they come from the release artifacts, whose SHA-256 the brain checks before extraction, and an archive that
  tries to write outside its folder is refused.
- `/import` is mounted read only: imported models are linked, never copied or modified.
- The artifact repository is private while the project is. The download token (`SERVEURIA_RELEASETOKEN`) is sent with
  every artifact download, including one from a URL you give: do not point an install at a host you do not trust.

## Web search (Search module)

The brain fetches web pages for the Search module through one guarded client: it resolves the name itself and connects
only to public addresses (loopback, private ranges, link-local and cloud metadata, CGNAT, IPv6 unique-local, IPv4-mapped
IPv6 and multicast are refused), re-checks every redirect, and allows ports 80 and 443 only. The headless browser (pages
that need JavaScript) cannot be trusted with that rule on its own, so it runs on an internal Docker network with no route
out: its only way to the Internet is the brain's filtering proxy. Details and the other safeguards (robots.txt, rate
limits, prompt injection) are in [search.md](search.md#security).

## Updates

Pull the new image tag and `docker compose up -d`. The data volumes are kept; the database migrates itself at start.
Back up first ([backup.md](backup.md)).
