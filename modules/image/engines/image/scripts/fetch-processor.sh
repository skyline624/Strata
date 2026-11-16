#!/bin/sh
# Download the 9 processor files of Qwen-Image 2.1 (Qwen/Qwen-Image-2.1, processor/, about 16 MB) next to the other weights of
# the model "qwen-image-2.1", and print their manifest lines.
# Eight of them are small and not stored in Git LFS, so Hugging Face publishes only their git blob id: each file is checked
# against that id (and its size) here. tokenizer.json (11 MB) is in Git LFS: its pinned id is the sha256 of the content.
# The sha256 printed at the end is what to paste into engine.yaml (files of qwen-image-2.1) so the model store can
# download and verify them like the others.
# Usage: fetch-processor.sh [models dir]      (default: $SERVEURIA_MODELS_DIR, else ./models)
set -eu
REVISION=790c92633540aa0cb11d9abf19eb46d861714758
BASE=https://huggingface.co/Qwen/Qwen-Image-2.1/resolve/$REVISION/processor
DEST=${1:-${SERVEURIA_MODELS_DIR:-./models}}/qwen-image-2.1/processor
mkdir -p "$DEST"

# name size git-blob-id (40 hex) or LFS sha256 (64 hex)
while read -r name size oid; do
  [ -n "$name" ] || continue
  file=$DEST/$name
  if [ ! -f "$file" ] || [ "$(wc -c < "$file")" != "$size" ]; then
    curl -fsSL --retry 3 -o "$file.part" "$BASE/$name"
    mv "$file.part" "$file"
  fi
  got_size=$(wc -c < "$file")
  if [ "${#oid}" = 64 ]; then  # Git LFS file: the pinned id is the sha256 of the content
    got_oid=$(sha256sum "$file" | cut -d' ' -f1)
  else
    got_oid=$({ printf 'blob %s\0' "$got_size"; cat "$file"; } | sha1sum | cut -d' ' -f1)
  fi
  if [ "$got_size" != "$size" ] || [ "$got_oid" != "$oid" ]; then
    echo "$name: size or id differs from the pinned revision ($got_size bytes, $got_oid)" >&2
    exit 1
  fi
  echo "      - { path: processor/$name, bytes: $size, sha256: $(sha256sum "$file" | cut -d' ' -f1) }"
done <<LIST
added_tokens.json 707 b54f9135e44c1e81047e8d05cb027af8bc039eed
chat_template.jinja 5292 124386803f142761528f710e77ae483f5f8c4fc4
merges.txt 1671853 31349551d90c7606f325fe0f11bbb8bd5fa0d7c7
preprocessor_config.json 782 2fa6553554f69b4e3a6b742a75264ff9dff90ad0
special_tokens_map.json 613 ac23c0aaa2434523c494330aeb79c58395378103
tokenizer.json 11422654 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
tokenizer_config.json 5445 fec7f182135c384a08ea2fc9635566ca79c45afc
video_preprocessor_config.json 817 e32b1d90356f74457edbfca27aa1e121dab7cdc7
vocab.json 2776833 4783fe10ac3adce15ac8f358ef5462739852c569
LIST
