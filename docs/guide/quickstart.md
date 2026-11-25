# Quickstart

serveur-ia runs as one container. It owns your GPUs: it starts the engines that run the models, stops them to free the
cards, and serves a web console, an OpenAI/Anthropic compatible API and an MCP endpoint.

Engines (Maya, Inkling with vLLM, voice) are **not** in the image. The setup wizard installs the ones you enable from the release
artifacts, then fetches or imports their models.

## Requirements

| | |
|---|---|
| OS | Linux with Docker 24+ and the Compose plugin, or Windows 11 with WSL2 and Docker Desktop |
| GPU | NVIDIA driver 580 or newer for the CUDA 13 LLM engines, compute capability 8.6 (RTX 30 series) or newer |
| Container GPU access | [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| RAM and disk | depends on the modules, see [hardware.md](hardware.md) |

The LLM binaries of the release are compiled for `sm_86` (RTX 3090, A40...). Other architectures need a rebuild with
`ARCH=<sm>` (see `modules/llm/engines/<engine>/scripts/build.sh`).

## Linux

```sh
git clone https://github.com/skyline624/serveur-ia.git
cd serveur-ia
deploy/install.sh --check-only      # verifies Docker, the toolkit, the GPUs, RAM and disk
deploy/install.sh                   # writes deploy/.env, pulls the image, starts it
```

Options: `--tag v0.1.0` (image tag), `--home /srv/serveur-ia` (where `data/`, `models/` and `engines/` live),
`--import /srv/models` (models you already have, mounted read only), `--hosts sia.lan,192.168.1.20`
(names for the TLS certificate), `--lan` (listen on the network, read [security.md](security.md) first), `--build`
(build the image from the checkout).

Without the script: copy `deploy/compose.yaml` settings into a `.env` file (see the variables inside the file) and run
`docker compose -f deploy/compose.yaml up -d`.

## Windows (WSL2)

```powershell
deploy\install-wsl.ps1 -CheckOnly          # Windows build, NVIDIA driver, WSL2, Docker Desktop, GPU in WSL, memory
deploy\install-wsl.ps1 -SetWslMemory 96    # optional: give WSL 96 GiB (backs up .wslconfig first)
wsl --shutdown                             # needed once for the memory change
deploy\install-wsl.ps1                     # runs deploy/install.sh inside WSL
```

The script changes nothing on its own. `.wslconfig` is only edited with `-SetWslMemory`, after a timestamped copy.
Maya needs about 64 GiB. WSL gets half of the machine's RAM by default.
Keep the weights on the WSL file system or under `/mnt/<drive>` and mount them on `/import`.

## First start

1. Open `https://localhost:8443`. The certificate is self-signed: accept it once, or trust `var/data/tls/cert.pem`.
2. The wizard creates the administrator, shows the host (cards, memory), lets you pick modules, **installs the engines**
   of those modules (a download of a few hundred MB, checked with SHA-256), then downloads or imports the models.
3. A last step makes one real call per module.

Everything the wizard does is available over the API (`/openapi/v1.json`):

```sh
curl -k -c jar -H 'Content-Type: application/json' -d '{"userName":"admin","password":"..."}' https://localhost:8443/api/setup/admin
curl -k -c jar -b jar -H 'Content-Type: application/json' -d '{"userName":"admin","password":"..."}' https://localhost:8443/api/auth/login
CSRF=$(curl -ks -b jar -c jar https://localhost:8443/api/auth/csrf | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')
curl -k -b jar -H "X-CSRF: $CSRF" -H 'Content-Type: application/json' -X POST https://localhost:8443/api/engines/voice/install -d '{}'
```

`POST /api/engines/{id}/install` takes no body (release artifact `{id}-{version}-linux-x64.tar.gz` and its `.sha256`
from `SERVEURIA_RELEASEURL`, default the latest GitHub release) or `{"artifact": "<url or absolute path>", "sha256": "<hex>"}`.
It answers `202 {"taskId": "..."}`; follow it on `/api/tasks/{id}`. A local artifact without `sha256` needs a
`<file>.sha256` next to it. The release repository is private while the project is: set `SERVEURIA_RELEASETOKEN` (or `GITHUB_TOKEN`).

## Using it

Create a key in the console (Keys). Scopes: `llm`, `audio`, `mcp` (and `admin`, which you should not hand out).

```sh
curl -k https://localhost:8443/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"Hello"}]}'
curl -k https://localhost:8443/v1/audio/transcriptions -H "Authorization: Bearer $KEY" -F file=@meeting.wav
```

The Integrations page of the console shows the exact settings for OpenAI clients, Claude Code and MCP
(`https://<host>:8443/mcp`).

## Engine artifacts (maintainers)

```sh
deploy/engines/build-artifact-voice.sh out/artifacts     # package the Python voice engine
modules/llm/engines/maya/scripts/build.sh                 # build Maya with CUDA 13
deploy/engines/build-artifact-maya.sh out/artifacts       # engine folder + binaries
deploy/engines/build-artifact-inkling.sh out/artifacts    # pinned vLLM wheel with the Ampere patch
```

Each produces `<id>-<version>-linux-x64.tar.gz` and a `.sha256`. The release workflow publishes the image and the voice
artifact when a `v*` tag is pushed. Build Maya on a host with the CUDA toolchain and attach the artifact to the release:

```sh
gh release upload v0.1.0 out/artifacts/maya-1.1.56-linux-x64.tar.gz out/artifacts/maya-1.1.56-linux-x64.tar.gz.sha256 --repo skyline624/serveur-ia
```

## Known limits

- **Maya pack.** Prepare `{data}/maya-s24/pack` from the GGUF files using Maya's tools before starting the engine.
- Upgrading an installed engine to a newer manifest version is not automated; install the new image, then install the
  new artifact into a fresh `engines/` folder.
