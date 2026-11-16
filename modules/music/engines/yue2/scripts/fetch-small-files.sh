#!/bin/sh
# Download the two small files of YuE2-3B that the engine reads (qwen.tiktoken, 2.5 MB, and yue2_generation_config.json) next to
# the other weights of the model "yue2-3b", and print their manifest lines.
# Neither is stored in Git LFS, so Hugging Face publishes only their git blob id: each file is checked against that id (and its
# size) here. The sha256 printed at the end is what to paste into engine.yaml (files of yue2-3b) so the model store can download
# and verify them like the others.
# Usage: fetch-small-files.sh [models dir]      (default: $SERVEURIA_MODELS_DIR, else ./models)
set -eu
REVISION=14fc6c6f146441b1dd6363fcb2e01e82a6914cb7
BASE=https://huggingface.co/m-a-p/YuE2-3B/resolve/$REVISION
DEST=${1:-${SERVEURIA_MODELS_DIR:-./models}}/yue2-3b
mkdir -p "$DEST"

# name size git-blob-id (40 hex)
while read -r name size oid; do
  [ -n "$name" ] || continue
  file=$DEST/$name
  if [ ! -f "$file" ] || [ "$(wc -c < "$file")" != "$size" ]; then
    curl -fsSL --retry 3 -o "$file.part" "$BASE/$name"
    mv "$file.part" "$file"
  fi
  got_size=$(wc -c < "$file")
  got_oid=$({ printf 'blob %s\0' "$got_size"; cat "$file"; } | sha1sum | cut -d' ' -f1)
  if [ "$got_size" != "$size" ] || [ "$got_oid" != "$oid" ]; then
    echo "$name: size or id differs from the pinned revision ($got_size bytes, $got_oid)" >&2
    exit 1
  fi
  echo "      - { path: $name, bytes: $size, sha256: $(sha256sum "$file" | cut -d' ' -f1) }"
done <<LIST
qwen.tiktoken 2561218 9b9b0e0416d84d7c88333eb261c77e5fe2d7f7be
yue2_generation_config.json 466 f8214009f5bb5425319e4519b12e4853ad72acf3
LIST
