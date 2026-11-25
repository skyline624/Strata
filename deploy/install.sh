#!/usr/bin/env bash
# Installs serveur-ia on a Linux host with Docker and NVIDIA GPUs: checks the prerequisites, writes .env, starts the
# container and prints the address of the setup wizard.
#
# Usage: deploy/install.sh [--tag TAG] [--home DIR] [--lan] [--hosts NAMES] [--import DIR] [--search] [--yacy] [--creative] [--build] [--check-only]
#   --tag TAG       image tag (default: latest)
#   --home DIR      folder for data/, models/, engines/ (default: ./var next to compose.yaml)
#   --lan           listen on every interface instead of 127.0.0.1 (read docs/guide/security.md first)
#   --hosts NAMES   extra names/addresses for the self-signed certificate, comma separated
#   --import DIR    folder with models you already have, mounted read only on /import
#   --search        install the native Search runtimes (SearXNG and Chromium)
#   --yacy          install YaCy alongside the native Search runtimes
#   --creative      build and mount the native listening, TRELLIS and Blender runtimes
#   --osint         install the native OSINT runtimes and document index
#   --build         build the image from this checkout instead of pulling it
#   --check-only    only verify the prerequisites
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=latest home=$here/var bind=127.0.0.1 hosts="" import="" search=0 yacy=0 osint=0 creative=0 build=0 check_only=0
while [ $# -gt 0 ]; do
  case $1 in
    --tag) tag=$2; shift 2 ;;
    --home) home=$(mkdir -p "$2" && cd "$2" && pwd); shift 2 ;;
    --lan) bind=0.0.0.0; shift ;;
    --hosts) hosts=$2; shift 2 ;;
    --import) import=$2; shift 2 ;;
    --search) search=1; shift ;;
    --yacy) search=1; yacy=1; shift ;;
    --creative) creative=1; shift ;;
    --osint) osint=1; shift ;;
    --build) build=1; shift ;;
    --check-only) check_only=1; shift ;;
    -h|--help) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

fail=0
ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

echo "Checking the host"
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  ok "docker $(docker version --format '{{.Server.Version}}')"
else
  bad "docker is missing, or this user cannot reach it (add yourself to the docker group)"
fi
if docker compose version >/dev/null 2>&1; then ok "docker compose $(docker compose version --short)"; else bad "docker compose plugin is missing"; fi

if command -v nvidia-smi >/dev/null 2>&1; then
  ok "driver: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd ';' -)"
else
  bad "nvidia-smi not found: install the NVIDIA driver"
fi
# The container toolkit is what gives containers the cards.
if [ "$fail" = 0 ]; then
  if docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu24.04 nvidia-smi -L >/tmp/sia-gpu-check.txt 2>&1; then
    ok "containers see the GPUs ($(grep -c '^GPU' /tmp/sia-gpu-check.txt) card(s))"
  else
    bad "a container cannot use the GPUs: install nvidia-container-toolkit and run 'sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker'"
  fi
fi

ram_gib=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$ram_gib" -ge 80 ]; then ok "RAM ${ram_gib} GiB (enough for Maya and Inkling)"
elif [ "$ram_gib" -ge 16 ]; then warn "RAM ${ram_gib} GiB: fine for the Audio module; Maya needs about 64 GiB"
else bad "RAM ${ram_gib} GiB: not enough, the voice engine alone wants 8 GiB"; fi

mkdir -p "$home"
free_gib=$(df -BG --output=avail "$home" | tail -n 1 | tr -dc '0-9')
if [ "$free_gib" -ge 150 ]; then ok "disk: ${free_gib} GiB free in $home"
elif [ "$free_gib" -ge 30 ]; then warn "disk: ${free_gib} GiB free in $home (allow room for Maya or Inkling weights and their runtimes)"
else bad "disk: only ${free_gib} GiB free in $home"; fi

[ "$fail" = 0 ] || { echo "Fix the failures above and run this script again."; exit 1; }
[ "$check_only" = 0 ] || exit 0

echo "Writing $here/.env"
mkdir -p "$home/data" "$home/models" "$home/engines"
# The container runs as uid 1000.
if [ "$(id -u)" = 0 ]; then chown 1000:1000 "$home/data" "$home/models" "$home/engines"
elif [ "$(id -u)" != 1000 ]; then
  warn "you are not uid 1000: making the folders world-writable so that the container (uid 1000) can use them"
  chmod 777 "$home/data" "$home/models" "$home/engines"
fi
if [ -n "$import" ]; then import=$(cd "$import" && pwd); else mkdir -p "$home/import"; import=$home/import; fi
# .env is rewritten below: retain the existing SearXNG secret and Tor proxy.
searx_secret=""
tor_proxy=${SERVEURIA_SEARCH__TORPROXYURL-}
searx_tor_proxy=${SERVEURIA_SEARCH__SEARXNGTORPROXYURL-}
if [ -f "$here/.env" ]; then
  searx_secret=$(sed -n 's/^SEARXNG_SECRET=//p' "$here/.env" | head -n 1)
  if [ -z "${SERVEURIA_SEARCH__TORPROXYURL+x}" ]; then
    tor_proxy=$(sed -n 's/^SERVEURIA_SEARCH__TORPROXYURL=//p' "$here/.env" | head -n 1)
  fi
  if [ -z "${SERVEURIA_SEARCH__SEARXNGTORPROXYURL+x}" ]; then
    searx_tor_proxy=$(sed -n 's/^SERVEURIA_SEARCH__SEARXNGTORPROXYURL=//p' "$here/.env" | head -n 1)
  fi
fi
case $tor_proxy$searx_tor_proxy in
  *$'\r'*|*$'\n'*) echo 'The Tor proxy URL must fit on one line.' >&2; exit 2 ;;
esac
if [ "$search" = 1 ] && [ -z "$searx_secret" ]; then
  searx_secret=$(openssl rand -hex 32 2>/dev/null || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
fi
compose=compose.yaml
workers=()
if [ "$creative" = 1 ]; then
  for weight in ecoute trois_d visages; do
    [ -d "$import/studio-modules/$weight" ] || { echo "Missing model directory: $import/studio-modules/$weight" >&2; exit 1; }
  done
  runtimes="$home/module-runtimes/creative"
  if [ ! -d "$runtimes" ]; then
    mkdir -p "$home/module-runtimes"
    staging=$(mktemp -d "$home/module-runtimes/.creative-XXXXXXXX")
    docker buildx build --output "type=local,dest=$staging" "$here/creative"
    mv -T "$staging" "$runtimes"
  fi
  for binary in ecoute/runtime/environnements/ecoute/bin/python trellis2/runtime/environnements/trellis2/bin/python blender/blender; do
    # The virtual environments use the container's absolute /opt/python symlinks.
    [ -L "$runtimes/$binary" ] || [ -x "$runtimes/$binary" ] || { echo "Incomplete creative runtime: $binary" >&2; exit 1; }
  done
  compose+=:creative/compose.yaml
fi
if [ "$search" = 1 ]; then compose+=:modules/compose.search.yaml; workers+=(searxng playwright); fi
if [ "$yacy" = 1 ]; then workers+=(yacy); fi
if [ "$osint" = 1 ]; then
  compose+=:modules/compose.documents.yaml:modules/compose.osint.yaml
  workers+=(crawl4ai qdrant spiderfoot)
  index_key=$(sed -n 's/^SERVEURIA_QDRANT_KEY=//p' "$here/.env" 2>/dev/null | head -n 1 || true)
  if [ -z "$index_key" ]; then index_key=$(openssl rand -hex 32); fi
  for volume in serveur-ia_osint-index serveur-ia_spiderfoot-data; do
    if docker volume inspect "$volume" >/dev/null 2>&1 && [ ! -f "$home/module-runtimes/.migrated" ]; then
      echo "Existing production volume $volume. Migrate it before activating the native runtimes (docs/modules/native-workers.md)." >&2
      exit 1
    fi
  done
fi
umask 077
{
  echo "SERVEURIA_TAG=$tag"
  echo "SERVEURIA_HOME=$home"
  echo "SERVEURIA_BIND=$bind"
  echo "SERVEURIA_IMPORT_DIR=$import"
  [ -z "$hosts" ] || echo "SERVEURIA_TLSHOSTS=$hosts"
  [ -z "$searx_secret" ] || echo "SEARXNG_SECRET=$searx_secret"
  [ -z "$tor_proxy" ] || printf 'SERVEURIA_SEARCH__TORPROXYURL=%s\n' "$tor_proxy"
  [ -z "$searx_tor_proxy" ] || printf 'SERVEURIA_SEARCH__SEARXNGTORPROXYURL=%s\n' "$searx_tor_proxy"
  if [ "$yacy" = 1 ]; then echo "SERVEURIA_SEARCH__YACYENABLED=true"; fi
  echo "COMPOSE_FILE=$compose"
  if [ "$osint" = 1 ]; then echo "SERVEURIA_QDRANT_KEY=$index_key"; fi
} > "$here/.env"

chmod 600 "$here/.env"

cd "$here"
if [ "${#workers[@]}" -gt 0 ]; then
  sudo python3 "$here/modules/install.py" --home "$home" --env-file "$here/.env" "${workers[@]}"
fi
if [ "$build" = 1 ]; then docker compose build; else docker compose pull; fi
docker compose up -d

echo "Waiting for the brain"
for _ in $(seq 1 60); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q serveur-ia)" 2>/dev/null)" = healthy ]; then
    echo
    echo "serveur-ia is up. Open https://localhost:8443 (self-signed certificate: your browser will warn once)"
    [ "$bind" = 127.0.0.1 ] || echo "and https://<this machine>:8443 from the network."
    echo "The wizard creates the administrator and installs the engines."
    [ "$search" = 0 ] || echo "Search module enabled with native workers."
    exit 0
  fi
  sleep 2
done
echo "The brain is not healthy yet: docker compose -f $here/compose.yaml logs serveur-ia" >&2
exit 1
