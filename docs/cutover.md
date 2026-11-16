# Cut-over: serveur-ia replaces the old system (2026-11-16)

This page is the run book of the switch on the home server (Ubuntu 24.04, 2x RTX 3090, LAN address `192.168.1.33`).
It records what runs now, what each client must change, how to go back, and how to update.

## What runs now

| | |
|---|---|
| Folder | `/mnt/donnees/serveur-ia-prod` |
| Code | `repo/`: clone of `main`, local tag `prod-2026-11-16` (no GitHub release). Image `ghcr.io/skyline624/serveur-ia:prod-2026-11-16`, built from that clone |
| Compose | `repo/deploy/compose.yaml` plus `compose.prod.yaml` (next to `repo/`); `repo/deploy/.env` selects both through `COMPOSE_FILE` |
| Address | `https://192.168.1.33` (port 443, also `https://127.0.0.1`), self-signed certificate (names `192.168.1.33`, `serveur-ia`) |
| Data | `data/` (database, media, TLS, links to the Strata and Maya packs), `models/` (links), `engines/` (voice, strata, maya) |
| Weights | read only: `/mnt/donnees/strata`, `/mnt/donnees/maya/models/Maya-S24`, `voice-models/` (copy of the voice models). Imported without copy |
| Engine artifacts | `artifacts/` (`voice-0.1.0`, `strata-0.1.58`, `maya-1.1.56`, each with its `.sha256`) |
| Accounts, keys | `IDENTIFIANTS.txt` (mode 600, owner `pc`): the `admin` console account and one key per client |
| Profile, modules | profile `normal`; modules LLM and Audio enabled |
| Restart | `restart: unless-stopped`; the container comes back with the machine |

`compose.prod.yaml` adds to the stock compose file: the loopback listener `127.0.0.1:443`, the read-only weight mounts, the
artifacts mount, `Logging__LogLevel__Microsoft.EntityFrameworkCore.Database.Command=Warning` (the stock log level prints
every SQL command) a bounded Docker log (50 MB x 5) and `stop_grace_period: 120s`: with Maya loaded, a 10 s stop made Docker kill the container
(exit 137, a zombie `maya` process, the cards held until it went away). Stop it with a loaded engine only through
`docker compose stop`, and give it the time.

The certificate to trust on clients is `/mnt/donnees/serveur-ia-prod/data/tls/cert.pem`. The old Caddy root certificate
(under `/mnt/donnees/gestion/donnees/caddy`) is of no use any more.

## Behaviour to know

- The brain never unloads an engine on a timer. An LLM engine (and the voice engine) stays loaded until another request
  needs the cards. Restart the container to get the cards back at once.
- Strata and Maya exclude each other: a request for the other one stops the idle engine and starts the new one.
  Measured: cold start of Strata about 135 s, of Maya about 110-150 s. Clients that time out before that fail on the
  first request after a switch: use a read timeout of at least 5 minutes.
- The voice engine runs on the CPU while an LLM holds the cards (it does not wait, it does not stop the LLM). A 2-speaker
  English clip of about 1 minute transcribes in about 4 s; a short speech synthesis takes about 1 s.

## Checked on the day (through `https://192.168.1.33`, with the client keys)

| Check | Result |
|---|---|
| `GET /v1/models` | 200, both LLMs listed; no key and a wrong key 401; a key without the `llm` scope 403 |
| `POST /v1/chat/completions`, Strata, non-stream and stream | answer "Paris", 57 SSE chunks and `[DONE]` |
| `POST /v1/messages`, Strata, non-stream and stream (Claude Code format), `count_tokens` | 200; 1.2 s warm; full event sequence |
| Switch to Maya, then back to Strata | Strata stopped, Maya started, answer "Rome is the capital of Italy." after 150 s; back to Strata after 137 s |
| `POST /v1/audio/transcriptions` while Strata (then Maya) held both cards | voice engine on the CPU, no wait: 4.2 s (3.5 s with Maya); the LLM kept its cards |
| `POST /v1/audio/speech` | 200, WAV 24 kHz mono, 0.9 s |
| MCP `initialize`, `tools/list`, `tools/call chat` | works with the `hermes` key |
| Console | `GET /` 200, setup done, `admin` login 200 |

## Client by client

The old gateway answered on `https://192.168.1.33` (Caddy, port 443); serveur-ia answers on the same address and port, so
**the base URL does not change**. What changes: the key (the old keys are not imported, new ones were issued), the
certificate, and some routes. A key is named like its client in `IDENTIFIANTS.txt`.

| Client | Old | New | Key (name in `IDENTIFIANTS.txt`, scopes) |
|---|---|---|---|
| **SillyTavern** (chat) | `https://192.168.1.33/v1/chat/completions` through the `inference-sillytavern` network (`http://gestion:9000`); UI on `https://192.168.1.33:8446` | `https://192.168.1.33/v1/chat/completions`, models `qwen3.8-flash-next-iq3s` or `glm-5.3-flash`; UI: see below | `sillytavern` (llm) |
| **Hermes** | same gateway, `/v1/chat/completions` and `/mcp`; dashboard on `https://192.168.1.33:8447` | `https://192.168.1.33/v1` and `https://192.168.1.33/mcp`; dashboard: see below | `hermes` (llm, mcp) |
| **TalkTrack** | `https://192.168.1.33/audio/...` (native audio routes: transcribe, speakers) and `/v1/audio/transcriptions` | `POST /v1/audio/transcriptions`; persons and voices under `/api/audio/persons`, `/api/audio/voices`, `/api/audio/transcriptions` (all accept the key) | `talktrack` (audio) |
| **VaMX mod** (game) | `http://192.168.1.33:8080` plain HTTP, only from the game PC: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/audio/*`, `/v1/voices*`, `/gestion/mode-jeu` | `https://192.168.1.33/v1/chat/completions`, `/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech`; voices under `/api/audio/voices`. **HTTPS only** | `vamx` (llm, audio) |
| **Claude Code** | `claude mcp add --transport http serveur-ia https://192.168.1.33/mcp --header "Authorization: Bearer <key>"`, and the Anthropic `/v1/messages` route | same command and URL; `ANTHROPIC_BASE_URL=https://192.168.1.33`, `ANTHROPIC_AUTH_TOKEN=<key>`, model `qwen3.8-flash-next-iq3s`; Node must trust the certificate: `NODE_EXTRA_CA_CERTS=<path to cert.pem>` | `claude-code` (llm, mcp) |
| **Console / admin scripts** | `https://192.168.1.33/` with an API key (`POST /gestion/connexion`); `/gestion/*` | `https://192.168.1.33/` with the `admin` account (user name and password, `POST /api/auth/login`); `/api/*` with a session or with the `admin-cli` key | `admin` account, `admin-cli` (admin) |

The first successful request to a model other than the loaded one waits for the switch (see above).

### Routes that changed

| Old route | New |
|---|---|
| `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/models` | same |
| `/v1/messages/count_tokens` | same (new) |
| `/v1/responses` (OpenAI Responses) | gone |
| `/v1/audio/transcriptions`, `/v1/audio/speech` | same |
| other `/v1/audio/*`, `/v1/voices*`, native `/audio/*` | `/api/audio/transcriptions`, `/api/audio/voices`, `/api/audio/persons`, `/api/audio/summaries` |
| `/mcp` | same URL; tools renamed and reduced: `chat`, `list_models`, `transcribe`, `summarize`, `speak`, `list_persons`, `scheduler_status`, `list_profiles` (only those the key's scopes allow) |
| `/gestion/*` (state, queue, keys, game mode, login) | `/api/scheduler`, `/api/keys`, `/api/profiles`, `/api/auth/*`; the game mode becomes a scheduler profile (`/api/profiles`, `POST /api/profiles/{name}/activate`); only `normal` exists in this install |
| `/v1/taches/*`, `/v1/fichiers`, studio, Vane, OSINT routes | gone (modules not written yet) |

### What disappears

- **LibreTranslate imitation** (`/v1/traductions/libre`, used by SillyTavern's translation extension): gone. Translate
  with a chat call, or point the extension at another provider.
- **Game port 8080 in clear text**: gone. The VaMX mod only speaks HTTP, so it **cannot reach serveur-ia until it has
  an HTTPS path**: either a local proxy on the game PC that terminates TLS towards `https://192.168.1.33`, or the optional
  HTTP port of the container (`compose.yaml`, commented line `127.0.0.1:8080`) behind a reverse proxy of your own that
  allows the game PC only. Neither is set up.
- **Ports 8446 and 8447** (SillyTavern and Hermes UIs through Caddy), the `/gestion` console, vLLM, studio, Vane,
  OSINT, the "jeu" scope. Old persons and voiceprints: the old pyannote centroids are not compatible with the new
  embeddings (sherpa-onnx ERes2Net): enrol the persons again from new audio. TTS reference voices can be imported again
  as they are (`POST /api/audio/voices`).

### SillyTavern and Hermes

They are not part of serveur-ia: they are **clients**, and their containers (`sillytavern`, `hermes`) are untouched and
stopped. Restart them yourself once repointed:

1. Settings: SillyTavern, Chat Completion, source "Custom (OpenAI-compatible)", URL `https://192.168.1.33/v1`, key
   `sillytavern`. Hermes: custom OpenAI-compatible provider with base URL `https://192.168.1.33/v1`, key `hermes`; its
   MCP server `https://192.168.1.33/mcp`. Both previously used `http://gestion:9000` on private Docker networks that
   serveur-ia is not on.
2. Both run Node/Python inside Docker and must trust the certificate: mount `data/tls/cert.pem` into the container and set
   `NODE_EXTRA_CA_CERTS` (SillyTavern) or `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` (Hermes), or put the names in the
   certificate and trust it system-wide.
3. Their UIs were published by Caddy on 8446 and 8447. The containers still publish `127.0.0.1:8100` and
   `127.0.0.1:9119`: reach them by SSH tunnel (`ssh -L 8100:127.0.0.1:8100 serveur-ia`) or add your own proxy.
4. SillyTavern: keep "Include Body Parameters" `max_tokens_reponse_seule: true`; both engines count the reasoning in
   `max_tokens`.

## Rolling back

Both stacks want port 443 and the two GPUs: stop serveur-ia first, then start the old one. Nothing of the old system was
removed (containers, images, data under `/mnt/donnees/gestion` and friends).

```sh
# 1. stop serveur-ia (keeps the container, the data and the engines)
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
nvidia-smi --query-gpu=memory.used --format=csv     # both cards must be back near 0 MiB, and `ss -tlnp | grep ':443 '` empty

# 2. old system, in this order: socket proxy, gateway, Caddy, then the services and clients
docker start gestion-docker
docker start gestion
docker start gestion-caddy
docker start audio-transcription-1 studio-sequences studio-sequences-web qdrant crawl4ai spiderfoot vane
docker start sillytavern hermes
```

`llm-vllm` has `restart: no`: the old gateway starts the LLM engines on demand (see `deploy/legacy/systemd` for the units
it used). Do not start it by hand. `reglages-gpu.service` and `demande-systeme.path` were never stopped. Clients then use
their old keys and the old Caddy certificate again (the old gateway's data was not touched). To go forward again:
`docker stop` the old ones in reverse order, then `docker compose start` in `repo/deploy`.

## Updating

```sh
cd /mnt/donnees/serveur-ia-prod/repo
git fetch --tags origin && git status -sb                  # clean tree expected
# 1. back up (stops the brain for a few seconds; see docs/guide/backup.md)
cd deploy && docker compose stop
tar -C /mnt/donnees/serveur-ia-prod -czf ~/serveur-ia-data-$(date +%F).tar.gz data
# 2. new code and image
git -C .. pull --ff-only origin main && git -C .. tag prod-$(date +%F)
sed -i "s/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-$(date +%F)/" .env
docker compose build && docker compose up -d
```

The database migrates itself at start; do not start an older image on a migrated database. If the engine manifests
changed version, build the new artifact (`deploy/engines/build-artifact-*.sh`, Strata and Maya with `BUILD_DIR=` pointing
at a GPU build), put it in `artifacts/`, and install it with `POST /api/engines/{id}/install`
(`{"artifact": "/artifacts/<file>"}`) into a fresh `engines/` folder. The old version stays in `engines/` until you remove it.
