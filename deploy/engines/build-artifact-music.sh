#!/bin/sh
# Music artifact (YuE2): engine.yaml, the engine package serveur_ia_music, the shared DiffSynth base package serveur_ia_diffsynth
# and its requirements.txt (engines/diffsynth-common, also used by the video and image engines).
# The brain creates the virtual environment from requirements.txt on install. No binaries, no weights (the model store
# downloads those).
# Usage: build-artifact-music.sh [out dir]      (default: <repo>/out/artifacts)
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
OUT=${1:-$ROOT/out/artifacts}
SRC=$ROOT/modules/music/engines/yue2
COMMON=$ROOT/engines/diffsynth-common

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp "$SRC/engine.yaml" "$COMMON/requirements.txt" "$STAGE/"
mkdir "$STAGE/scripts" && cp "$SRC/scripts/fetch-small-files.sh" "$STAGE/scripts/"
(cd "$SRC" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - serveur_ia_music) | tar -C "$STAGE" -xf -
(cd "$COMMON" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - serveur_ia_diffsynth) | tar -C "$STAGE" -xf -

package_artifact "$STAGE" "$OUT"
