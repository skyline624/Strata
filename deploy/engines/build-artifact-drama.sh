#!/bin/sh
# Drama engine artifact (audio, Drama 3 on Maya): engine.yaml, requirements.txt, the Python adapter and service (serve/drama_grpc.py, serve/drama_server.py)
# and build/: maya-drama, maya-drama-codec and the libraries they load (llama.cpp's, CUDA runtime, cuBLAS, NCCL), all in one folder. The brain creates the
# virtual environment from requirements.txt on install. No weights: the GGUF files are converted locally and imported (see engine.yaml).
# Both binaries are built in docker ON the server (CUDA 13, sm_86) by tools/drama/build.sh and tools/drama/codec/build.sh of the Maya tree;
# SKIP_BUILD=1 packages an existing build folder (BUILD_DIR, default <maya>/build-drama).
# Usage: build-artifact-drama.sh [out dir]      (default: <repo>/out/artifacts)
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
OUT=${1:-$ROOT/out/artifacts}
MAYA=$ROOT/modules/llm/engines/maya
SRC=$ROOT/modules/audio/engines/drama
BUILD_DIR=${BUILD_DIR:-$MAYA/build-drama}
BINARIES="maya-drama maya-drama-codec libcudart.so.13 libcublas.so.13 libcublasLt.so.13 libnccl.so.2 libmtmd.so.1 libllama.so.1 libggml.so.1 libggml-base.so.1 libggml-cpu.so.1 libggml-cuda.so.1"

if [ -z "${SKIP_BUILD:-}" ]; then
  sh "$MAYA/tools/drama/build.sh"
  sh "$MAYA/tools/drama/codec/build.sh"
fi
for b in $BINARIES; do
  [ -f "$BUILD_DIR/$b" ] || { echo "missing $BUILD_DIR/$b: run $MAYA/tools/drama/build.sh then codec/build.sh" >&2; exit 1; }
done

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
cp "$SRC/engine.yaml" "$SRC/requirements.txt" "$STAGE/"
mkdir "$STAGE/serve" "$STAGE/build"
cp "$MAYA/serve/drama_grpc.py" "$MAYA/serve/drama_server.py" "$STAGE/serve/"
for b in $BINARIES; do
  cp -L "$BUILD_DIR/$b" "$STAGE/build/$b"
done

package_artifact "$STAGE" "$OUT"
