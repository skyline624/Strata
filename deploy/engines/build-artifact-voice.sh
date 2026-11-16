#!/bin/sh
# Voice engine artifact: dotnet publish for linux-x64 (framework-dependent, ONNX Runtime CUDA natives included).
# Usage: build-artifact-voice.sh [out dir]      (default: <repo>/out/artifacts)
# Uses the dotnet 10 SDK of the host, or the mcr.microsoft.com/dotnet/sdk:10.0 image when there is none.
set -eu
. "$(dirname -- "$0")/lib.sh"
ROOT=$(repo_root)
OUT=${1:-$ROOT/out/artifacts}
PROJECT=modules/audio/engines/voice/ServeurIa.Engines.Voice
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

if command -v dotnet >/dev/null 2>&1; then
  (cd "$ROOT" && dotnet publish "$PROJECT" -c Release -r linux-x64 --self-contained false -o "$STAGE")
else
  # Same user as the host so that the output stays removable.
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp/home -e DOTNET_CLI_HOME=/tmp/home -e DOTNET_NOLOGO=1 \
    -v "$ROOT":/src -v "$STAGE":/out -w /src mcr.microsoft.com/dotnet/sdk:10.0 \
    dotnet publish "$PROJECT" -c Release -r linux-x64 --self-contained false -o /out
fi

# Debug symbols and the Windows natives are of no use on Linux.
find "$STAGE" -name '*.pdb' -delete
rm -rf "$STAGE/runtimes/win-x64"
rm -f "$STAGE"/onnxruntime.dll "$STAGE"/onnxruntime_providers_*.dll

package_artifact "$STAGE" "$OUT"
