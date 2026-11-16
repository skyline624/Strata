#!/bin/sh
# Compile Strata (strata, libstrata_kq.so, strata-vision) for the RTX 3090 (sm_86) in the maya-toolchain:cuda13-nvtx
# image (CUDA 13.0). Output: <engineDir>/build/{strata,libstrata_kq.so,strata-vision,libcublas*.so.13,libcudart.so.13}.
# Options as upstream's packaging/build_cuda_linux.sh, one architecture. Env: IMAGE, CPUS (12), MEMORY (48g),
# ARCH (86), PORTABLE (ON: AVX2 baseline like the released binary; OFF: -march=native), CMAKE_DIR/NINJA (host cmake).
# Needs docker and python3 on the host and network access (llama.cpp source, once).
set -eu
ENGINE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
IMAGE=${IMAGE:-maya-toolchain:cuda13-nvtx}
CPUS=${CPUS:-12}; MEMORY=${MEMORY:-48g}; ARCH=${ARCH:-86}; PORTABLE=${PORTABLE:-ON}
# cmake is not in the image: the wheel in Maya's venv does (mounted read-only).
VENV=${VENV:-/mnt/donnees/maya/source/.venv}
CMAKE=${CMAKE:-$VENV/lib/python3.12/site-packages/cmake/data/bin/cmake}
LLAMA=$ENGINE/third_party/llama.cpp

# llama.cpp at the commit setup.py pins (ggml for the engine, mtmd for pictures); gitignored.
if [ ! -f "$LLAMA/ggml/CMakeLists.txt" ]; then
  python3 - "$ENGINE" <<'PY'
import re, sys, urllib.request, zipfile, shutil, pathlib, tempfile
e = pathlib.Path(sys.argv[1])
commit = re.search(r'^LLAMA_CPP_COMMIT = "(\w+)"', (e / "setup.py").read_text(), re.M).group(1)
tmp = pathlib.Path(tempfile.mkdtemp(dir=e / "third_party"))
z = tmp / "l.zip"
urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/archive/{commit}.zip", z)
with zipfile.ZipFile(z) as f:
    f.extractall(tmp, [m for m in f.namelist() if "/tools/ui/" not in m])
shutil.move(str(next(p for p in tmp.iterdir() if p.is_dir())), e / "third_party" / "llama.cpp")
shutil.rmtree(tmp)
PY
fi

mkdir -p "$ENGINE/build"
docker run --rm --cpus "$CPUS" --memory "$MEMORY" --pids-limit 4096 --user "$(id -u):$(id -g)" \
  -e HOME=/tmp/build-home -e ARCH="$ARCH" -e PORTABLE="$PORTABLE" -e CMAKE="$CMAKE" -e ENGINE="$ENGINE" -e JOBS="$CPUS" \
  -v "$ENGINE":"$ENGINE" -v "$VENV":"$VENV":ro -w "$ENGINE" --entrypoint /bin/sh "$IMAGE" -c '
  set -eu; mkdir -p "$HOME"
  export PATH=/usr/local/cuda/bin:$PATH
  "$CMAKE" -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=$PORTABLE -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_GGML_DIR="$ENGINE/third_party/llama.cpp"
  "$CMAKE" --build build --target strata strata_kq -j "$JOBS"
  "$CMAKE" -G Ninja -S tools/vision -B build/_vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$ENGINE/third_party/llama.cpp" \
    -DSTRATA_VISION_CUDA=ON -DSTRATA_PORTABLE=$PORTABLE -DGGML_CUDA_NCCL=OFF -DCMAKE_CUDA_ARCHITECTURES=$ARCH \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
  "$CMAKE" --build build/_vision --target strata-vision -j "$JOBS"
  cp build/_vision/bin/strata-vision build/strata-vision
  # CUDA runtime libraries the host does not have (the driver supplies libcuda only).
  for l in libcublas.so.13 libcublasLt.so.13 libcudart.so.13; do cp -L /usr/local/cuda/lib64/$l build/; done
'
echo "built: $ENGINE/build/strata $ENGINE/build/strata-vision"
