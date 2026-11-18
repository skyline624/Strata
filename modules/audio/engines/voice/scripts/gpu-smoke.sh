#!/usr/bin/env bash
# Reproducible validation of the voice engine on a Linux host with Docker and the NVIDIA container runtime:
# publish for linux-x64, check the native libraries, then run the Category=Models tests (which include BenchTests, the
# timings) on CPU and on GPU, sampling nvidia-smi so that "the GPU is really used" is a measurement, not a belief.
#
# Usage: gpu-smoke.sh [cpu] [cuda]         (default: both)
# Environment:
#   SERVEURIA_MODELS_DIR  models volume (scripts/fetch-models.sh), required
#   VOICE_TEST_AUDIO_DIR  folder with 0-four-speakers-zh.wav, 2-two-speakers-en.wav, 3-two-speakers-en.wav (VoxMind test_audio), required
#   GPU_DEVICE            GPU index for the cuda run (default 0)
#   NUGET_CACHE           NuGet packages cache on the host (default ~/.cache/voice-smoke-nuget)
#   OUT_DIR               where bench-<mode>.txt, gpu-<mode>.csv and test-<mode>.log go (default <repo>/out/gpu-smoke)
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
models=${SERVEURIA_MODELS_DIR:?set SERVEURIA_MODELS_DIR}
audio=${VOICE_TEST_AUDIO_DIR:?set VOICE_TEST_AUDIO_DIR}
gpu=${GPU_DEVICE:-0}
nuget=${NUGET_CACHE:-$HOME/.cache/voice-smoke-nuget}
out=${OUT_DIR:-$repo/out/gpu-smoke}
image=voice-smoke:qwen-cuda12
modes=("$@")
[ ${#modes[@]} -gt 0 ] || modes=(cpu cuda)
mkdir -p "$nuget" "$out"
rm -f "$out"/bench-*.txt "$out"/gpu-*.csv

docker image inspect "$image" >/dev/null 2>&1 || docker build -t "$image" -f "$here/gpu-smoke.Dockerfile" "$here/.."

# Same user as the host so that bin/ obj/ out/ stay deletable; HOME is a scratch dir for the dotnet CLI.
common=(--rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e NUGET_PACKAGES=/nuget -v "$nuget:/nuget" -v "$repo:/src" -w /src
        -e SERVEURIA_MODELS_DIR=/models -e VOICE_TEST_AUDIO_DIR=/audio -v "$models:/models:ro" -v "$audio:/audio:ro" -v "$out:/out")

echo "== publish linux-x64"
docker run --name voice-smoke-publish "${common[@]}" "$image" dotnet publish modules/audio/engines/voice/ServeurIa.Engines.Voice \
  -c Release -r linux-x64 --self-contained false -o /src/out/voice -v q -nologo
pub=$repo/out/voice
# sherpa-onnx's C API wants the VERS_1.23.2 symbols; the CUDA provider only exists next to Microsoft's library.
grep -q VERS_1.23.2 "$pub/libonnxruntime.so" || { echo "FAIL libonnxruntime.so has no VERS_1.23.2 symbols" >&2; exit 1; }
[ -f "$pub/libonnxruntime_providers_cuda.so" ] || { echo "FAIL libonnxruntime_providers_cuda.so missing from the publish" >&2; exit 1; }
echo "ok libonnxruntime.so ($(wc -c <"$pub/libonnxruntime.so") bytes, VERS_1.23.2) + libonnxruntime_providers_cuda.so"

run_mode() {
  local mode=$1 args=()
  [ "$mode" = cuda ] && args=(--gpus "\"device=$gpu\"")
  echo "== tests Category=Models, VOICE_ONNX_PROVIDER=$mode (load average: $(cut -d" " -f1-3 /proc/loadavg); timings mean little on a busy host)"
  local csv=$out/gpu-$mode.csv
  : >"$csv"
  # Independent GPU memory sampling (MiB, whole card) every 0.5 s; the cuda run must show a clear rise over the idle value.
  ( while :; do nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits >>"$csv" 2>/dev/null || true; sleep 0.5; done ) &
  local sampler=$!
  local rc=0
  docker run --name "voice-smoke-$mode" "${common[@]}" "${args[@]}" -e VOICE_ONNX_PROVIDER="$mode" -e VOICE_BENCH_OUT="/out/bench-$mode.txt" "$image" \
    dotnet test tests/ServeurIa.Engines.Voice.Tests -c Release --filter Category=Models \
    --logger "console;verbosity=detailed" -nologo >"$out/test-$mode.log" 2>&1 || rc=$?
  kill "$sampler" 2>/dev/null || true
  grep -E "^\s*(Passed|Failed|Skipped)|Test Run|Passed!|Failed!" "$out/test-$mode.log" | tail -n 25
  [ "$rc" = 0 ] || { echo "FAIL tests ($mode), see $out/test-$mode.log" >&2; return 1; }
  if [ "$mode" = cuda ]; then
    local idle peak
    idle=$(head -n1 "$csv"); peak=$(sort -n "$csv" | tail -n1)
    echo "GPU $gpu memory: idle ${idle} MiB, peak ${peak} MiB"
    [ "$peak" -gt $((idle + 500)) ] || { echo "FAIL the GPU was not used (no VRAM rise)" >&2; return 1; }
  fi
  echo "-- BENCH $mode"
  cut -d' ' -f2- "$out/bench-$mode.txt"
}

for m in "${modes[@]}"; do run_mode "$m"; done
echo "done; results in $out"
