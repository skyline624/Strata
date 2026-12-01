#!/bin/sh
# Build Strata 0.1.70 and its vision encoder for sm_86 in the CUDA 13 toolchain image.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
IMAGE=${IMAGE:-maya-drama-toolchain:cuda13}
CPUS=${CPUS:-12}; MEMORY=${MEMORY:-48g}; ARCH=${ARCH:-86}; PORTABLE=${PORTABLE:-ON}
mkdir -p "$ROOT/build"
docker run --rm --cpus "$CPUS" --memory "$MEMORY" --pids-limit 4096 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/build-home -e ARCH="$ARCH" -e PORTABLE="$PORTABLE" -e ROOT="$ROOT" -e JOBS="$CPUS" \
  -v "$ROOT":"$ROOT" -w "$ROOT" --entrypoint /bin/sh "$IMAGE" -c '
  set -eu; mkdir -p "$HOME"
  cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_PORTABLE="$PORTABLE" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
  cmake --build build --target strata -j "$JOBS"
  cmake -G Ninja -S terminal/tools/vision -B build/_vision -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON \
    -DSTRATA_PORTABLE="$PORTABLE" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
  cmake --build build/_vision --target strata-vision -j "$JOBS"
  cp build/_vision/bin/strata-vision build/strata-vision
  for l in libcublas.so.13 libcublasLt.so.13 libcudart.so.13; do cp -L /usr/local/cuda/lib64/$l build/; done
'
