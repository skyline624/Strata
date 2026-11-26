#!/bin/sh
# Voice engine artifact: Python implementation; the Studio image supplies both virtual environments.
# Usage: build-artifact-voice.sh [out dir]      (default: <repo>/out/artifacts)
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
OUT=${1:-$ROOT/out/artifacts}
SRC=$ROOT/modules/audio/engines/voice
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

(cd "$SRC" && tar --exclude='__pycache__' --exclude='*.pyc' -cf - \
  engine.yaml studio_voice.py transcription_server qwen_tts_worker) | tar -C "$STAGE" -xf -
cp "$ROOT/engines/python-sdk/engine_memory.py" "$STAGE/"
package_artifact "$STAGE" "$OUT"
