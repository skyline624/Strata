#!/bin/sh
# Download the 7 processor files of MiniMax H3 (MiniMaxAI/MiniMax-H3, FL2VA/processor/, about 11.5 MB) next to the other
# weights of the model "minimax-h3-support", and print their manifest lines.
# They are small and not stored in Git LFS, so Hugging Face publishes only their git blob id: each file is checked against
# that id (and its size) here, and the sha256 printed at the end is what to paste into h3/engine.yaml (files of
# minimax-h3-support) so the model store can download and verify them like the others.
# Usage: fetch-processor.sh [models dir]      (default: $SERVEURIA_MODELS_DIR, else ./models)
set -eu
REVISION=42ed227ee7df40d41602854ae760620d6eb651fe
BASE=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/$REVISION/FL2VA/processor
DEST=${1:-${SERVEURIA_MODELS_DIR:-./models}}/minimax-h3-support/FL2VA/processor
mkdir -p "$DEST"

# name size git-blob-id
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
    echo "$name: size or git blob id differs from the pinned revision ($got_size bytes, $got_oid)" >&2
    exit 1
  fi
  echo "      - { path: FL2VA/processor/$name, bytes: $size, sha256: $(sha256sum "$file" | cut -d' ' -f1) }"
done <<LIST
chat_template.json 5499 1081bacf1af7c7c6de4a585ce02cd0fd34e382da
merges.txt 1671839 20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0
preprocessor_config.json 390 2ea84a437d448ff71b08df68fdd949d5cc4ebb64
tokenizer.json 7032403 c6cc1014128b19d1fc46b1d30a23e3b1d35db421
tokenizer_config.json 11003 204d76f78dac6dedc820418c30bf01145de78a21
video_preprocessor_config.json 385 3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe
vocab.json 2776833 4783fe10ac3adce15ac8f358ef5462739852c569
LIST
