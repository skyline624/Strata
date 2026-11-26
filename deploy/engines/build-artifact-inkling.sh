#!/bin/sh
# Usage: build-artifact-inkling.sh [out dir]. Requires Python with the wheel package.
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
OUT=$(realpath -m "${1:-$ROOT/out/artifacts}")
SRC=$ROOT/modules/llm/engines/inkling
PYTHON=${PYTHON:-python3}

BASE=179ebd9896cff5fddc27f622649ff4c99ed5c733
AMPERE=186cf6c33ffc0b1b008ab3b1b4943c8bb661cc82
WHEEL=vllm-0.34.0rc1.dev1174+g179ebd989-cp38-abi3-manylinux_2_28_x86_64.whl
PATCHED_WHEEL=vllm-0.34.0rc1.dev1174+g179ebd989-cp38-abi3-linux_x86_64.whl
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
STAGE=$WORK/stage
mkdir "$STAGE"
BASE_WHEEL=${VLLM_BASE_WHEEL:-$WORK/$WHEEL}

if [ -z "${VLLM_BASE_WHEEL:-}" ]; then
  wheel_url=$(printf '%s' "$WHEEL" | sed 's/+/%2B/')
  curl -fLsS --retry 3 -o "$BASE_WHEEL" "https://wheels.vllm.ai/$BASE/$wheel_url"
fi
printf '%s  %s\n' 13a7e47e73a41f559d2e3dba966d304a995f7acad42fb12e48be692050c522c1 "$BASE_WHEEL" | sha256sum -c -
curl -fLsS --retry 3 -o "$WORK/ampere.diff" "https://github.com/vllm-project/vllm/compare/$BASE...$AMPERE.diff"
printf '%s  %s\n' 008763ef65bbf1b69d0adda5596cc3ae86e508ad1690623bbfaffcb9e1d7e6e7 "$WORK/ampere.diff" | sha256sum -c -

# PR #69165 changes only the Python Inkling runtime. Keep the corresponding upstream CUDA wheel binaries.
"$PYTHON" -m wheel unpack "$BASE_WHEEL" -d "$WORK"
UNPACKED=$WORK/vllm-0.34.0rc1.dev1174+g179ebd989
(cd "$UNPACKED" && git apply --include='vllm/models/inkling2/**' "$WORK/ampere.diff")
"$PYTHON" -m wheel pack "$UNPACKED" -d "$STAGE"
test -f "$STAGE/$PATCHED_WHEEL"

cp "$SRC/engine.yaml" "$SRC/adapter.py" "$STAGE/"
cat > "$STAGE/requirements.txt" <<EOF
--extra-index-url https://download.pytorch.org/whl/cu130
./$PATCHED_WHEEL
httpx==0.28.1
EOF
cp "$ROOT/engines/python-sdk/engine_memory.py" "$STAGE/"
package_artifact "$STAGE" "$OUT"
