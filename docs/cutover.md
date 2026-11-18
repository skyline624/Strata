# Production cutover

## Current deployment on 2026-11-18

| Item | Verified deployment |
|---|---|
| Console | `https://192.168.1.33` |
| Source | `/mnt/donnees/serveur-ia-prod/repo`, commit `8aa7a0b`, branch `codex/prod-8aa7a0b` |
| Image | `ghcr.io/skyline624/serveur-ia:prod-8aa7a0b`, built on the host from a Git archive |
| Audio | Python engine `voice/0.5.0`, two separate Python environments built from the PyTorch base |
| Mounts | All six bind mounts of the brain come from `/mnt/donnees/serveur-ia-prod`: `data`, `engines`, `models`, `import`, `voice-models`, `artifacts` |
| Imported assets | `import/studio-autonome/verified.json` lists 58 files verified by size and SHA-256. Weights on this filesystem share their inodes with their source. The active registry points to the new import tree. |
| Compose | `repo/deploy/compose.yaml` and `compose.prod.yaml`. The private `repo/deploy/.env` selects both files and the production tag. |
| Account data | 12 persons and 35 voiceprints after deployment |
| Previous working version | `prod-f144a86` uses the relocated weights. The pre-update database and Compose configuration are under `backups/projects-20261118T193648Z`. Restoring that database would discard subsequent production writes. |
| Verification records | `builds/f144a86/` and `builds/8aa7a0b/` under the production root |

The previous services and their historical storage remain on the host. Decommissioning requires the remaining functional recipes, a clean rebuild and machine reboot, and approval of the final deletion manifest. The sections below record earlier deployments and client configuration. Use the table above for the currently deployed image and model locations.

The console certificate is available at `/mnt/donnees/serveur-ia-prod/data/tls/cert.pem`.

## Behaviour to know

- Since `prod-2026-11-16d` the brain unloads an engine nobody has used for 900 s (setting `idleTimeoutSeconds`,
  `GET`/`PUT /api/scheduler/settings`, 0 = never; an engine manifest may set its own). This includes Maya and Strata: the
  next request then pays the cold start again (see below). A request that needs the cards still stops an idle engine at once.
  `POST /api/scheduler/instances/{id}/stop` (admin or console) stops an idle engine by hand: 202, 409 while it serves a request, 404 unknown.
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
| **SillyTavern** (Chat Translation extension, provider LibreTranslate) | `http://gestion:9000/v1/traductions/libre`, key in `api_key` | **`https://192.168.1.33/libretranslate/translate`**, API key = the `sillytavern` key typed in the extension (it travels as `api_key`); the old path `/v1/traductions/libre` still answers. See "Translation and Codex" | `sillytavern` (llm) |
| **Codex** (CLI) | OpenAI Responses API on the old gateway (`/v1/responses`, relayed to vLLM) | `https://192.168.1.33/v1`, `wire_api = "responses"`, model `qwen3.8-flash-next-iq3s` or `glm-5.3-flash`; `config.toml` in "Translation and Codex" | `codex` (llm, mcp) |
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
| `/v1/responses` (OpenAI Responses), `GET /v1/responses/{id}`, `POST /v1/responses/{id}/cancel` | back (new implementation, see "Translation and Codex") |
| `/v1/traductions/libre`, `/v1/traductions/libre/languages` (LibreTranslate imitation) | `/libretranslate/translate`, `/libretranslate/languages`; the old paths stay as aliases |
| `/v1/audio/transcriptions`, `/v1/audio/speech` | same |
| other `/v1/audio/*`, `/v1/voices*`, native `/audio/*` | `/api/audio/transcriptions`, `/api/audio/voices`, `/api/audio/persons`, `/api/audio/summaries` |
| `/mcp` | same URL; tools renamed and reduced: `chat`, `list_models`, `transcribe`, `summarize`, `speak`, `list_persons`, `scheduler_status`, `list_profiles` (only those the key's scopes allow) |
| `/gestion/*` (state, queue, keys, game mode, login) | `/api/scheduler`, `/api/keys`, `/api/profiles`, `/api/auth/*`; the game mode becomes a scheduler profile (`/api/profiles`, `POST /api/profiles/{name}/activate`); only `normal` exists in this install |
| `/v1/taches/*`, `/v1/fichiers`, studio, Vane, OSINT routes | gone (modules not written yet) |

### What disappears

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

## Translation and Codex (LibreTranslate and Responses routes)

Two compatibility layers of the LLM module, added after the cut-over (branch `feat/llmapi`, not deployed yet: they need a rebuilt image and the migration `LlmResponses`).

### SillyTavern translation (LibreTranslate)

Extensions, Chat Translation, provider **LibreTranslate**: API URL `https://192.168.1.33/libretranslate/translate`, API key = the `sillytavern` key. SillyTavern's server
posts `{"q", "source": "auto", "target", "format": "text", "api_key"}` to exactly the URL typed there and reads `translatedText`; its container must trust `data/tls/cert.pem` (as for chat).

| Route | Notes |
|---|---|
| `POST /libretranslate/translate` (also `POST /libretranslate`, and the old `POST /v1/traductions/libre`) | JSON, or urlencoded or multipart form. `q`: a string or (JSON) an array of strings; `source`: a code or `auto`; `target`; `format`: `text` or `html`; `api_key`. Answer `{"translatedText": "..."}` (an array for an array). At most 20 000 characters |
| `GET /libretranslate/languages` (also `/v1/traductions/libre/languages`) | the 50 languages of the old table (LibreTranslate codes plus `pt-BR`), each with every code as target |

- **Key**: `api_key` in the body (or the query) is accepted when the request has no `Authorization` and no `x-api-key` header; `Authorization: Bearer` and `x-api-key` work as everywhere. The key is checked like any other: scope `llm` (a console session passes too).
  Missing or wrong key: 401; wrong scope: 403. Errors on these routes are `{"error": "message"}` (LibreTranslate format), never the OpenAI envelope. There is no `/detect` route (the old gateway had none).
- **Translation**: the LLM translates through the scheduler with the old prompt (translation only, formatting kept, never obeys the text, HTML tags kept in `html` mode), temperature 0.2, reasoning off, one call per paragraph (blank lines copied as they are),
  and no call at all when the text is already in the target language (word-list detection for fr, en, es, de, it, pt).
- **Model**: setting `llm.translationModel` (`PUT /api/llm/settings` with `{"translationModel": "..."}`, admin; an empty value clears it). Without it: the model an LLM engine runs now (a translation never forces a switch between Strata and Maya), else the first model of Strata, else the first available.
- Language codes: SillyTavern's `zh-CN`, `zh-TW`, `pt-BR`, `no`... are accepted (`zh-CN` is Simplified Chinese, `zh-TW` is `zt`, Traditional).

### Codex (OpenAI Responses API)

`~/.codex/config.toml` on the machine that runs Codex (the key in the environment, the certificate trusted by the process: `SSL_CERT_FILE=<path to cert.pem>`, or `CODEX_CA_CERTIFICATE` on recent Codex versions):

```toml
model = "qwen3.8-flash-next-iq3s"
model_provider = "serveur-ia"

[model_providers.serveur-ia]
name = "serveur-ia"
base_url = "https://192.168.1.33/v1"
env_key = "SERVEUR_IA_KEY"        # the `codex` key
wire_api = "responses"
stream_idle_timeout_ms = 600000   # a model switch takes 2 to 3 minutes before the first byte
```

The model name must be one `GET /v1/models` lists (or an alias of the `llm.aliases` setting); Codex's own names (`gpt-5-codex`...) answer 404 `model_not_found`.

| Route | Notes |
|---|---|
| `POST /v1/responses` | `input` as a string or items (`message` with `input_text`, `output_text` or `input_image`; `function_call`; `function_call_output`; `reasoning`); `instructions`; function `tools`; `tool_choice`; `reasoning.effort`; `max_output_tokens`; `temperature`, `top_p`; `stream`; `store` (default true); `previous_response_id` |
| `GET /v1/responses/{id}` | a stored response of the same account (while it runs: a skeleton with status `in_progress`) |
| `DELETE /v1/responses/{id}` | forgets it |
| `POST /v1/responses/{id}/cancel` | cancels a response still being generated on another connection (status `cancelled`); a finished one answers 400 |

- **Stream events** (named by the `event:` line and by `type`, each with `sequence_number`; no `[DONE]`): `response.created`, `response.in_progress`, then per output item `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`,
  `response.output_text.done`, `response.content_part.done`, `response.output_item.done`. A reasoning item streams `response.reasoning_text.delta` and `.done` (content part `reasoning_text`); a function call streams `response.function_call_arguments.delta` and `.done`.
  The end is `response.completed` (with `usage`), or `response.incomplete` (token limit), or `response.failed` (engine error after the stream began). Errors before the stream begins are plain HTTP errors in the OpenAI envelope.
- **Chaining and storage**: with `store` true (the default) the response and the conversation up to it are kept per account for `llm.responses.retentionDays` days (default 30; 0 stores nothing; `PUT /api/llm/settings` with `{"responsesRetentionDays": n}`).
  `previous_response_id` replays that conversation before the new input. Codex sends `store: false` and the full history each time, so it never uses either.
- **Not supported**: `background: true` (400); tools other than `function` (web search, local shell, freeform `apply_patch` are ignored, so the model never calls them: use Codex's function tools); structured output formats (`text.format`); `reasoning.summary` (the raw reasoning is streamed as `reasoning_text`, no summary is produced);
  `n`; resuming a stream; `GET .../input_items`; encrypted reasoning.
- Tested with the official `OpenAI` SDK (2.15.0, `ResponsesClient`) and raw SSE on the fake engine; **not tried with a real Codex CLI** against Strata or Maya.

## Video and Image (deployed 2026-11-16, image `prod-2026-11-16b`)

Order followed, to repeat on a rebuild:

1. Stop the brain, copy `data/serveur-ia.db` (and `-wal`/`-shm` if present) to `backups/<timestamp>/`, build the image, `docker compose up -d`.
   The migrations `Video` and `Image` apply at start. The image carries Python 3.12 headers and gcc (Triton compiles a C helper at first use).
2. Artifacts: `sh repo/deploy/engines/build-artifact-video.sh h3|ltx artifacts/` and `build-artifact-image.sh artifacts/`, then
   `POST /api/engines/{video-h3,video-ltx,image-qwen}/install` with `{"artifact": "/artifacts/<file>"}`. Each installs a 6 GiB venv from PyPI and
   download.pytorch.org (torch 2.13 cu130): 400 to 470 s each.
3. Models, without copy: `POST /api/models/import` (admin key) with `{"engineId", "modelId", "fileMap": {manifest path: path in the container}, "alternatives": [...]}`.
   Container paths: `/studio/...` for the old weights, `/import/...` for what sits in `serveur-ia-prod/import/`. The sha256 of every file is checked
   (about 5 minutes for the 150 GB in all). The 7 H3 and 9 Qwen processor files are tiny: copy them once into `import/h3-processor/` and `import/qwen-processor/`
   (sha256 equal to the manifest lines; they come from the first dev downloads, `scripts/fetch-processor.sh`).

   | Model | Mapped onto |
   |---|---|
   | `video-h3/minimax-h3` | `/studio/diffusion/minimax_h3_{fl2va,ref2va}_pruned_int8_convrot.safetensors`, `/studio/encodeur/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
   | `video-h3/minimax-h3-support` | `/studio/vae/video/model.safetensors`, `/studio/vae/audio/model.safetensors`, `/import/h3-processor/*` |
   | `video-h3/minimax-h3-turbo` | `/studio/loras/turbo-ref2va-4pas.safetensors` |
   | `video-ltx/ltx-2.5` | text encoder, VAEs and upscaler from `/studio/ltx-2.5/...`; **DiT = the Stubelius remix** `/studio/ltx-2.5/diffusion_models/ltx2.5-Stubelius_remix_v1_int8_convrot.safetensors`, listed in `alternatives` (the official DiT is not on the server) |
   | `video-ltx/ltx-2.5-repackage` | `/studio/ltx-2.5/repackage/...` |
   | `image-qwen/qwen-image-2.1` | text encoder and VAE from `/studio/image/qwen-image-2.1/`, processor from `/import/qwen-processor/*`; **DiT = NoctQ V4** `/studio/image/dit/noctq-v4-base-bf16.safetensors` on shard 1 **and** shard 2, both in `alternatives` (the engine ignores shard 2 when shard 1 has not the official size) |

4. Licences (admin): `POST /api/models/{engine}/{model}/accept-license` for the six models (MiniMax H3 Community, LTX-2 Community, Qwen Research).
5. LoRA: `POST /api/loras/import` with a console session of `admin` (an admin key is refused: the route wants a console user or a key with the `video` or `image` scope):
   `{"name": "zq7vex-h3-1000", "baseModel": "minimax-h3", "path": "/studio/loras/zq7vex-h3-1000.safetensors"}`, same for 2000 and 3000.

Two patches were in the image and in the installed `image-qwen` when this was written (not committed then; merged upstream in e9e7f944b, so the `prod-2026-11-16c` image carries them from the repository):

- `ModelStore.ImportAsync` and `POST /api/models/import`: new optional `alternatives` list. A file named there keeps its own size and sha256 (recorded as they
  are) instead of those of the manifest, which an alternative DiT cannot have. Without it the import of the Stubelius and NoctQ DiT is refused with 422.
  Test: `ImportOfAnAlternativeFileKeepsItsOwnSizeAndHash`.
- Image engine `service.py` `_result`: no longer checks that the images are still on disk. The brain moves every image into the library as soon as its event
  arrives, so the check always failed after the first image and every generation ended Failed (the images were kept). Test:
  `test_images_the_client_already_took_do_not_fail_the_result`. The installed `engines/image-qwen/0.1.0/serveur_ia_image/service.py` and
  `artifacts/image-qwen-0.1.0-linux-x64.tar.gz` carry it.

Checked on the day (through `https://127.0.0.1`, admin key or console session, real engines):

| Check | Result |
|---|---|
| H3 text 768x448, 22 frames, Turbo | 101 s cold (engine start, encode 44 s, 6 steps, mux), 68 s warm; h264 768x448 24 fps, 22 frames, AAC |
| H3 continuation of that sequence | 68 s; 22 frames, AAC |
| H3 with LoRA `zq7vex-h3-2000` (+ Turbo) | 100 s |
| LTX text 768x448, 25 frames, Stubelius DiT | 140 s cold; h264, 25 frames, AAC |
| Montage of 2 sequences (LTX, H3), fade 0.3 s | 2.8 s; 1280x720, 1.667 s (0.925 + 1.042 - 0.3) |
| Image 1024x1024, count 2, 20 steps | 101 s cold; both images visible at +97 s and +98 s (the engine decodes after all the denoising steps) |
| Image edit from a generated image, 20 steps, strength 0.7 | 51 s warm |
| Chat (Strata) sent 5 s into a video | waited for the video (98 s), Strata started, answer after 249 s in all; then a video evicted Strata (134 s), then a chat evicted the video engine (134 s) |
| Console pages | `/video/create`, `/video/library`, `/video/montage`, `/image/create`, `/image/library` answer 200 and the bundle holds the routes (not rendered in a browser: that needs the admin password) |

## Music (deployed 2026-11-16, image `prod-2026-11-16c`)

Update done as in "Updating": the brain was stopped (21 s), `data/serveur-ia.db` copied to `backups/20261116-163759/` (integrity check ok), `repo/` reset to
`origin/main` 9bcdd3a32 (its five modified files were identical to e9e7f944b, the copy of the old diff is `local-patches-before-9bcdd3a.diff`), image built, `.env`
set to `prod-2026-11-16c`, `docker compose up -d`. The migration `Music` (tables `music_Playlists`, `music_PlaylistTracks`) applied at start; `/health` 200; SkiaSharp
native (`/opt/serveur-ia/app/libSkiaSharp.so`) loads (the thumbnail endpoint answers). The Music module needs no engine and no new model.
`ops/e2e-music.py` is the end-to-end script (console session, data created and removed through the API).

## Songs (YuE2) (deployed 2026-11-16, image `prod-2026-11-16d`)

Update done as in "Updating", building before stopping: `repo/` fast-forwarded to `origin/main` e59495318 (tree clean, only the untracked `deploy/.env`),
`SERVEURIA_TAG=prod-2026-11-16d docker compose build`, brain stopped (22 s), `data/serveur-ia.db` copied to `backups/20261116-185713/` (integrity check ok),
`.env` set to `prod-2026-11-16d`, `docker compose up -d`. The migration `MusicSongs` (table `music_Songs`) applied at start; `/health` 200; no `fail` line in the log
(the DataProtection "No XML encryptor" warning is old). `GET /api/scheduler/settings` answers `{"idleTimeoutSeconds":900}`, the video, image and playlist lists and `/v1/models` answer 200.

1. Artifact: `sh repo/deploy/engines/build-artifact-music.sh artifacts/` (49 KB, no weights), then `POST /api/engines/music-yue2/install` with `{"artifact": "/artifacts/music-yue2-0.1.0-linux-x64.tar.gz"}`:
   408 s (venv, torch cu130 and diffsynth from PyPI).
2. Models, without copy, `POST /api/models/import` (admin) with the studio files as they are (no `alternatives`: every sha256 equals the manifest, the two small files `qwen.tiktoken` and
   `yue2_generation_config.json` are already in the studio folder, nothing was copied into `import/`):
   `music-yue2/yue2-3b` = `/studio/musique/yue2-3b/{model.safetensors,qwen.tiktoken,yue2_generation_config.json}`, `music-yue2/yue2-vae` = `/studio/musique/yue2-vae/model.safetensors`.
   Both `Ready` (source `Imported`).
3. Licences (admin): `POST /api/models/music-yue2/yue2-3b/accept-license` and `.../yue2-vae/accept-license` (CC BY-NC 4.0, non-commercial use only). `GET /api/music/models` then shows `yue2-3b` `Ready`, `licenseAccepted: true`.

Checked on the day (console session of `admin`, real engine; the test data was deleted through the API afterwards):

| Check | Result |
|---|---|
| Maya loaded by a chat (`glm-5.3-flash`, 110 s cold), then a song (EN verse and chorus, chain of thought full, 30 steps) | Maya `Stopping` reason `Eviction` after 2 s; it ignored Shutdown and SIGTERM and was killed at +20 s (exit 137, as before; both cards were free about 18 s after the stop began); `music-yue2` started at +22 s on GPU 1, ready after 13.5 s. Task stages (s after the request): `queued` 0, `abc` 43.6, `tokens` 60.9, `synthesis` 109.5, `decode` 116.3, `import` 118.4, `done` 118.7. **Total wait 119 s** for 60.9 s of audio |
| Peak VRAM (nvidia-smi every second) | `music-yue2`: 8.4 GiB (8396 MiB) on one card, the other card stays free; Maya before it: 22.8 GiB on each card |
| Stored WAV | pcm_s16le, 48 kHz, 2 channels, 60.92 s, 11.7 MB; RMS -15.9 dB, peak 0 dB (not silence) |
| Warm songs (engine already loaded) | with a given ABC score (the one returned by `/api/music/scores`): 76 s, 74.9 s of audio, score kept as given; vary of the first song: 64 s, 61.5 s of audio, new seed, same score |
| `POST /api/music/scores` | 202; warm 25-31 s (`queued`, `abc`, `done`); `resultJson` has `abcScore` (959 characters) and `seed` |
| Cancel during `tokens` | task `Cancelled` at once (204), song `Cancelled`; the card fell from 8.4 GiB to 372 MiB (the CUDA context of the engine, which stays `Ready`); the next score ran (25 s) |
| Playlist | `POST /api/music/playlists/{id}/tracks/from-song` 200 (title from the first lyrics line, notes = style); deleting the song while the playlist holds it 409; playlist deleted 204 |
| Manual stop | idle `music-yue2`: 202, `Stopping` reason `Manual`, gone after 3 s, both cards 1 MiB; busy: 409; unknown id: 404 |
| Idle unload (setting 120 s) | `Stopping` reason `Idle` 121.9 s after the last request, gone at 123.9 s, both cards 1 MiB. Setting restored to 900 s (`GET` confirms) |
| Console | `/music/create` and `/music/playlists` 200; the bundle `index-*.js` holds `music/create`, the non-commercial banner, `idleTimeoutSeconds` and `from-song` (not rendered in a browser) |

Cleanup: the four songs (one cancelled) and the test playlist were deleted through the API; the library holds no audio file; no key was created (console session, no cookie file).
Scripts: `ops/e2e-songs-a.py` (Maya then song), `e2e-songs-b.py` (scores, given score, vary, cancel, playlist), `e2e-songs-c.py` (manual stop, idle unload); logs `e2e-songs-{a,b,c}.log` next to `ops/`.

## Maya vision on the installed Maya 1.1.56 (2026-11-16, evening)

Done on prod without a new image or artifact (same engine version, so no install). Source: repo `8358d031c`.

- Backup before: `backups/20261116-231803/` (`serveur-ia.db` through the sqlite backup API, integrity ok; `maya-engine/engine.yaml` and `maya-engine/config/maya-s24*.json`, the previous versions).
- Copied (sha256 checked after the copy): `engines/maya/1.1.56/build/maya-vision` (66961f2d...5bc43; the CUDA libraries next to it were already identical, `ldd` inside the container resolves everything with `LD_LIBRARY_PATH=build`), `engines/maya/1.1.56/engine.yaml` (= repo version, it already held the `idleTimeoutSeconds: 0` / `startupTimeoutSeconds: 1200` edits), `config/maya-s24.json`, `config/maya-s24.game.json`.
- Added only (nothing existing touched): `/mnt/donnees/maya/models/Maya-S24/vision/mmproj-GLM-5.3-Flash-F16.gguf` (3627575d...fde882) and `GLM-5.3-Flash-vocab.gguf` (8f53cb1b...105912), seen as `/weights/maya/vision/`.
- `docker compose stop` + `up -d`: healthy after 37 s. The model then showed `Downloading` (two vision files `Pending`), as expected.
- `POST /api/models/import` with the 3 GGUF paths as registered plus the 2 vision paths: task Succeeded in 162 s, model `glm-5.3-flash` Ready, 5 files Ready, 95 839 150 048 bytes.
- Checked: `/v1/models` says `vision: true` for `glm-5.3-flash` once READY; `/v1/chat/completions` with a PNG (text "MAYA 4721" and a red rectangle): right answer in 5.7 s; with a photo (cat): right description in 6.2 s; Anthropic `/v1/messages` image block: right answer in 4.9 s. VRAM 22.8 GB on each card, unchanged after image requests (the encoder borrows 2.19 GB from the expert cache of card 0 and gives it back). Text speed warm: 31.5 tok/s (253 tokens, 8.0 s). Cold start of Maya with the first request: about 126 s. Maya is left loaded (idle timeout 0).

### Rolling back the Maya vision

No database change was made except the model record (files list), so the copy in `backups/20261116-231803/` is only needed to restore that record.

```sh
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
B=/mnt/donnees/serveur-ia-prod/backups/20261116-231803; E=/mnt/donnees/serveur-ia-prod/engines/maya/1.1.56
cp -a $B/maya-engine/engine.yaml $E/engine.yaml
cp -a $B/maya-engine/config/*.json $E/config/
rm $E/build/maya-vision                                    # optional, unused without the "vision" entry
cp -a $B/serveur-ia.db /mnt/donnees/serveur-ia-prod/data/serveur-ia.db   # drops the 2 vision files from the model record; loses anything written since
docker compose up -d
```

Without the database restore, the model keeps two extra files and the old manifest lists three: re-import it with the 3 GGUF paths only. The files under `/mnt/donnees/maya/models/Maya-S24/vision/` can stay.

## Anthropic system role and effort (deployed 2026-11-16, image `prod-2026-11-16e`)

Update done as in "Updating", building before stopping: `repo/` fast-forwarded to `origin/main` 4aa20b4e5 (tree clean, only the untracked `deploy/.env`), local tag `prod-2026-11-16e`,
image built, brain stopped (52 s), `data/serveur-ia.db` copied to `backups/20261116-235952/` (sqlite backup API, integrity ok), `.env` set to `prod-2026-11-16e`, `docker compose up -d`.
No migration. sha256 of the Maya and Strata `engine.yaml` and `config/*.json` identical before and after (the engine volume is not touched by the rebuild).

Checked: container healthy, `/health` 200, no `fail`/`crit` line in the log. `/v1/models` lists both models; `vision: true` shows for `glm-5.3-flash` once Maya is loaded (150 s cold chat, 200).
Anthropic `/v1/messages` on `qwen3.8-flash-next-iq3s`: leading `system` field plus a `role: system` message 200 (158 s, includes the Strata load); `role: system` in the middle of `messages` with
`thinking: adaptive` and `output_config.effort: max` 200 (1.1 s warm).

### Rolling back to `prod-2026-11-16d`

```sh
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
sed -i "s/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-2026-11-16d/" .env && docker compose up -d
```

The database was not migrated by this update, so the copy in `backups/20261116-235952/` is only needed if data is damaged.

## Search and OSINT preview (2026-11-18, image `prod-2026-11-18b`)

The Search backend and console are deployed, with SearXNG and Playwright in the `search` compose profile. Their URLs and the generated SearXNG secret are kept in `repo/deploy/.env`; neither companion publishes a host port. The browser only reaches the Internet through the brain's filtering proxy.

The first pre-Search backup is `backups/20261118-003342-search/` (database through the SQLite backup API, integrity checked, `.env` and `compose.prod.yaml`). The final update backup is `backups/20261118-003957-search/`. Models, engine artifacts and client credentials were preserved. Search migrations apply on startup. The Search module was enabled while preserving the other module selections.

The console has research, history, raw search, page reading and administrator settings. It shows actual model/browser health, live queries and page outcomes, partial answers, citations and HTML/PDF/JavaScript source badges, in French and English.

Checks:

- Web build and lint pass; all 210 web tests pass with file parallelism disabled. Two existing chat tests were timing-sensitive in the parallel run and pass in isolation and in the complete serial run.
- Server .NET suite: 766 passed, 18 Music tests skipped without ffmpeg. All 57 Music tests then pass in the SDK image with ffmpeg. The publication-date fix passes all 29 Search unit tests; formatting passes.
- Real production APIs: search returns five results; direct HTML and forced browser reads succeed; loopback, LAN and metadata URLs are refused with 400. A French research succeeds in 147.5 s including Maya's cold start, with two queries, four pages/references and a partial answer observed. An unsourced-paragraph warning is retained. Cancellation returns 204 and the research becomes Cancelled. Only the two generated test researches were deleted.
- The Playwright NuGet driver initially had owner-only execution. The Dockerfile now grants execution to the runtime user and runs `node --version` as that user during the build.
- Undated pages return `published: null`, rather than year 1.

The existing OSINT mock-up from the Claude Code session is versioned at `web/public/mockups/osint.html` and served at `/mockups/osint.html`, linked as **OSINT · Maquette** in the administrator menu. Its scans, findings and settings are explicitly simulated; it does not call SpiderFoot. The functional backend on `feat/osint` is not merged or deployed by this update.

Rollback to `prod-2026-11-18a` only reverts the publication-date fix and needs no database restore. Rolling back to `prod-2026-11-16e` requires stopping the brain, restoring the pre-Search database and `.env` from `backups/20261118-003342-search/`, then starting the previous image. Restoring that database loses writes made since the backup; the old model and media files remain on disk.

## OSINT and archived pages (2026-11-18)

The `/osint` console requires an administrator account. The old `/mockups/osint.html` address redirects to it. SpiderFoot checks public domain DNS and certificates. Crawl4AI extracts text from HTML already fetched by the brain, and Qdrant stores it for keyword lookup in the current account. `search`, `osint` and `osint-docs` run together with no public ports on the companion services.

The pre-OSINT SQLite and environment backup is `backups/20261118-020703-osint/`. To revert, stop the brain and the three OSINT companions, restore that database and `.env`, and start the previous image. Restoring SQLite discards changes written since the backup. Keep the Qdrant volume separately to preserve archived pages.

## Rolling back from Songs

The `MusicSongs` migration changes the database: restore the copy taken before the update and start the previous image (Music playlists, no songs).

```sh
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
cp -a /mnt/donnees/serveur-ia-prod/backups/20261116-185713/serveur-ia.db /mnt/donnees/serveur-ia-prod/data/serveur-ia.db
sed -i "s/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-2026-11-16c/" .env && docker compose up -d
```

Everything written since the backup (songs, playlists, media records, keys, accounts, the idle setting) is lost with the database copy; library files stay on disk. The engine `music-yue2` and its
models stay in `engines/` and the model store (the old brain ignores them).

## Rolling back from Music

The Music migration changes the database: restore the copy taken before the update and start the previous image.

```sh
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
cp -a /mnt/donnees/serveur-ia-prod/backups/20261116-163759/serveur-ia.db /mnt/donnees/serveur-ia-prod/data/serveur-ia.db
sed -i "s/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-2026-11-16b/" .env && docker compose up -d
```

Everything written since the backup (playlists, media, keys, accounts) is lost with the database copy; library files stay on disk.

## Rolling back from Video and Image

The Video and Image migrations change the database: the previous image must not start on it. Restore the copy taken before the update:

```sh
cd /mnt/donnees/serveur-ia-prod/repo/deploy && docker compose stop
cp -a /mnt/donnees/serveur-ia-prod/backups/20261116-110826/serveur-ia.db /mnt/donnees/serveur-ia-prod/data/serveur-ia.db
sed -i "s/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-2026-11-16/" .env && docker compose up -d
```

The engines `video-h3`, `video-ltx` and `image-qwen` stay in `engines/` (the old brain ignores them). Everything written since the backup (media, LoRA
records, accounts, keys) is lost with the database copy. `compose.prod.yaml.bak-2026-11-16` in the same folder is the previous override
(the extra `/studio` mount is harmless for the old image).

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
