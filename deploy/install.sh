#!/usr/bin/env bash
# Installs serveur-ia on a Linux host with Docker and NVIDIA GPUs: checks the prerequisites, writes .env, starts the
# container and prints the address of the setup wizard.
#
# Usage: deploy/install.sh [--tag TAG] [--home DIR] [--lan] [--hosts NAMES] [--import DIR] [--build] [--check-only]
#   --tag TAG       image tag (default: latest)
#   --home DIR      folder for data/, models/, engines/ (default: ./var next to compose.yaml)
#   --lan           listen on every interface instead of 127.0.0.1 (read docs/guide/security.md first)
#   --hosts NAMES   extra names/addresses for the self-signed certificate, comma separated
#   --import DIR    folder with models you already have, mounted read only on /import
#   --build         build the image from this checkout instead of pulling it
#   --check-only    only verify the prerequisites
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tag=latest home=$here/var bind=127.0.0.1 hosts="" import="" build=0 check_only=0
while [ $# -gt 0 ]; do
  case $1 in
    --tag) tag=$2; shift 2 ;;
    --home) home=$(mkdir -p "$2" && cd "$2" && pwd); shift 2 ;;
    --lan) bind=0.0.0.0; shift ;;
    --hosts) hosts=$2; shift 2 ;;
    --import) import=$2; shift 2 ;;
    --build) build=1; shift ;;
    --check-only) check_only=1; shift ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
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
if [ "$ram_gib" -ge 80 ]; then ok "RAM ${ram_gib} GiB (enough for Strata and Maya)"
elif [ "$ram_gib" -ge 16 ]; then warn "RAM ${ram_gib} GiB: fine for the Audio module; Strata needs about 72 GiB and Maya 64 GiB"
else bad "RAM ${ram_gib} GiB: not enough, the voice engine alone wants 8 GiB"; fi

mkdir -p "$home"
free_gib=$(df -BG --output=avail "$home" | tail -n 1 | tr -dc '0-9')
if [ "$free_gib" -ge 150 ]; then ok "disk: ${free_gib} GiB free in $home"
elif [ "$free_gib" -ge 30 ]; then warn "disk: ${free_gib} GiB free in $home (Strata's weights alone are 83 GB; the voice models 2.7 GB)"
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
{
  echo "SERVEURIA_TAG=$tag"
  echo "SERVEURIA_HOME=$home"
  echo "SERVEURIA_BIND=$bind"
  echo "SERVEURIA_IMPORT_DIR=$import"
  [ -z "$hosts" ] || echo "SERVEURIA_TLSHOSTS=$hosts"
} > "$here/.env"

cd "$here"
if [ "$build" = 1 ]; then docker compose build; else docker compose pull; fi
docker compose up -d

echo "Waiting for the brain"
for _ in $(seq 1 60); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' "$(docker compose ps -q serveur-ia)" 2>/dev/null)" = healthy ]; then
    echo
    echo "serveur-ia is up. Open https://localhost:8443 (self-signed certificate: your browser will warn once)"
    [ "$bind" = 127.0.0.1 ] || echo "and https://<this machine>:8443 from the network."
    echo "The wizard creates the administrator and installs the engines."
    exit 0
  fi
  sleep 2
done
echo "The brain is not healthy yet: docker compose -f $here/compose.yaml logs serveur-ia" >&2
exit 1
