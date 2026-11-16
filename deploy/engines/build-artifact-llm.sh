#!/bin/sh
# Strata or Maya artifact: the engine folder (Python adapter, configs, data, requirements.txt, licences) plus the
# compiled binaries of its build/ folder. The brain creates the virtual environment from requirements.txt on install.
# The binaries come from modules/llm/engines/<engine>/scripts/build.sh (CUDA 13, sm_86 by default): run it first, or
# point BUILD_DIR at an existing build folder.
# Usage: build-artifact-llm.sh strata|maya [out dir]      (default: <repo>/out/artifacts)
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
ENGINE_ID=${1:?usage: build-artifact-llm.sh strata|maya [out dir]}
OUT=${2:-$ROOT/out/artifacts}
SRC=$ROOT/modules/llm/engines/$ENGINE_ID
BUILD_DIR=${BUILD_DIR:-$SRC/build}
case "$ENGINE_ID" in
  strata) BINARIES="strata strata-vision libstrata_kq.so libcublas.so.13 libcublasLt.so.13 libcudart.so.13" ;;
  maya)   BINARIES="maya maya-ds4 maya-vision libcublas.so.13 libcublasLt.so.13 libcudart.so.13" ;;
  *) echo "unknown engine '$ENGINE_ID' (strata or maya)" >&2; exit 1 ;;
esac

for b in $BINARIES; do
  [ -f "$BUILD_DIR/$b" ] || { echo "missing $BUILD_DIR/$b: run modules/llm/engines/$ENGINE_ID/scripts/build.sh" >&2; exit 1; }
done

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
# Everything the Python adapter needs; C++ sources, third-party code, build trees, tests and docs stay out.
(cd "$SRC" && tar \
  --exclude=./third_party --exclude=./build --exclude=./src --exclude=./include --exclude=./cmake --exclude=./docs \
  --exclude=./tests --exclude=./docker --exclude=./metal --exclude=./sycl --exclude=./spark --exclude=./integrations \
  --exclude=./packaging --exclude=./.venv --exclude='__pycache__' --exclude='test_*.py' --exclude='*.bat' \
  --exclude='README.*.md' --exclude='*.pyc' -cf - .) | tar -C "$STAGE" -xf -
mkdir -p "$STAGE/build"
for b in $BINARIES; do
  cp -L "$BUILD_DIR/$b" "$STAGE/build/$b"
done

package_artifact "$STAGE" "$OUT"
