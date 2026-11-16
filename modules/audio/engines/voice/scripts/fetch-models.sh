#!/usr/bin/env bash
# Downloads the models listed in engine.yaml into <models-dir>/<model id>/<file path> and checks every sha256.
# Files already present with the right hash are skipped, so the script can be re-run safely.
#
# Usage: fetch-models.sh <models-dir> [model-id ...]
#   Without model ids, everything is fetched. f5-tts-en (1.4 GB, non-commercial licence) can be left out
#   by naming the other ids: parakeet-tdt-0.6b-v3-int8 3dspeaker-eres2net-base-sv-zh-cn-16k
#   pyannote-segmentation-3-0 kokoro-multi-lang-v1_0
# Needs: bash, curl, awk, sha256sum (or shasum).
set -euo pipefail

dest=${1:?usage: fetch-models.sh <models-dir> [model-id ...]}
shift
only=" $* "
manifest="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../ServeurIa.Engines.Voice/engine.yaml"

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# One "id|repo|revision|path|bytes|sha256" line per file.
list_files() {
  awk '
    /^  - id: /        { id = $3 }
    /^    repo: /      { repo = $2 }
    /^    revision: /  { rev = $2 }
    /^      - \{ path: / {
      line = $0
      sub(/^      - \{ path: /, "", line); sub(/ \}$/, "", line)
      split(line, f, /, (bytes|sha256): /)
      print id "|" repo "|" rev "|" f[1] "|" f[2] "|" f[3]
    }' "$manifest"
}

failed=0
while IFS='|' read -r id repo rev path bytes sum; do
  if [ "$only" != "  " ] && [[ "$only" != *" $id "* ]]; then continue; fi
  target="$dest/$id/$path"
  if [ -f "$target" ] && [ "$(wc -c <"$target" | tr -d ' ')" = "$bytes" ] && [ "$(sha256 "$target")" = "$sum" ]; then
    echo "ok       $id/$path"
    continue
  fi
  # espeak-ng voice files have spaces and "!" in their names.
  urlpath=$(printf '%s' "$path" | sed -e 's/%/%25/g' -e 's/ /%20/g' -e 's/!/%21/g' -e 's/#/%23/g' -e 's/?/%3F/g')
  case "$repo" in
    https://*) url="$repo/$rev/$urlpath" ;;
    *) url="https://huggingface.co/$repo/resolve/$rev/$urlpath" ;;
  esac
  mkdir -p "$(dirname "$target")"
  echo "fetch    $id/$path ($bytes bytes)"
  rm -f "$target.part"
  curl -fsSL --retry 3 -o "$target.part" "$url"
  if [ "$(sha256 "$target.part")" = "$sum" ]; then
    mv "$target.part" "$target"
  else
    rm -f "$target.part"
    echo "MISMATCH $id/$path: sha256 differs from engine.yaml" >&2
    failed=1
  fi
done < <(list_files)

[ "$failed" = 0 ] && echo "all models verified in $dest"
exit "$failed"
