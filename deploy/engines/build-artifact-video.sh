#!/bin/sh
# Video artifact: <engine>/engine.yaml, the engine package serveur_ia_video, the shared DiffSynth base package
# serveur_ia_diffsynth and its requirements.txt (engines/diffsynth-common, also used by the image engine).
# The brain creates the virtual environment from requirements.txt on install and manages model weights separately.
# Usage: build-artifact-video.sh h3 [out dir]      (default: <repo>/out/artifacts)
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
ENGINE=${1:?usage: build-artifact-video.sh h3 [out dir]}
OUT=${2:-$ROOT/out/artifacts}
SRC=$ROOT/modules/video/engines/video
COMMON=$ROOT/engines/diffsynth-common
case "$ENGINE" in h3) ;; *) echo "unknown engine '$ENGINE' (h3)" >&2; exit 1 ;; esac

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp "$SRC/$ENGINE/engine.yaml" "$COMMON/requirements.txt" "$STAGE/"
mkdir "$STAGE/scripts" && cp "$SRC/scripts/fetch-processor.sh" "$STAGE/scripts/"
(cd "$SRC" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - serveur_ia_video) | tar -C "$STAGE" -xf -
(cd "$COMMON" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - serveur_ia_diffsynth) | tar -C "$STAGE" -xf -

package_artifact "$STAGE" "$OUT"
