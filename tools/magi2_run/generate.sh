#!/usr/bin/env bash
# J6, the whole chain: prompt -> text encoder -> strata-magi2 generate -> decode -> mp4 (preview only, no refiner).
#
#   generate.sh -p "a red fox in snow" -o /mnt/donnees/serveur-ia-dev/magi2/out/fox [-s 100] [-r 42] [-a <stable-audio-open-1.0.safetensors>] [-- extra args of `generate`]
#   generate.sh -f prompt.txt -o ...
#
# Each stage is its own process, so its RAM and VRAM are given back before the next one starts; after each stage the script checks that the cards are
# free again.  It refuses to start (and to continue) when a card has more than 4 GiB in use that is not ours: the production engines share these cards.
# Files in the output dir: emb.safetensors (text), latents.safetensors, clip.mp4, generate.log (the progress lines of the 100 steps).
set -euo pipefail

R=${MAGI2_ROOT:-/mnt/donnees/serveur-ia-dev/magi2}
D=${MAGI2_REPO:-$R/strata-magi2}
PY=${PY:-/mnt/donnees/serveur-ia-prod/engines/video-h3/0.1.2/.venv/bin/python}   # read-only reuse of a production venv: torch cu130, transformers, tokenizers, scipy, soundfile
BIN=${BIN:-$D/build-magi2/strata-magi2}
INDEX=$R/weights/magi2/diffusion_models/magi2_preview_int8_convrot.safetensors.index.json
MAX_USED_MIB=4096
export CUDA_DEVICE_ORDER=PCI_BUS_ID LD_LIBRARY_PATH=$D/build-magi2/lib PYTHONDONTWRITEBYTECODE=1 MAGI2_ROOT=$R

prompt= pfile= out= steps=100 seed=42 audio=
while getopts "p:f:o:s:r:a:" o; do
  case $o in p) prompt=$OPTARG;; f) pfile=$OPTARG;; o) out=$OPTARG;; s) steps=$OPTARG;; r) seed=$OPTARG;; a) audio=$OPTARG;; *) exit 2;; esac
done
shift $((OPTIND - 1))
[ "${1:-}" = "--" ] && shift
[ -n "$out" ] && { [ -n "$prompt" ] || [ -n "$pfile" ]; } || { sed -n '2,9p' "$0"; exit 2; }
[ -n "$pfile" ] && prompt=$(cat "$pfile")

gpus_free() {   # every card under MAX_USED_MIB
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F', *' -v max=$MAX_USED_MIB '$2 > max { printf "GPU %s: %s MiB in use\n", $1, $2; bad = 1 } END { exit bad }'
}
need() { [ -e "$1" ] || { echo "generate.sh: missing $1 ($2)" >&2; exit 1; }; }

need "$BIN" "build it: docker run ... cmake --build build-magi2 --target strata-magi2"
need "$INDEX" "preview weights"
need "$R/weights/qwen3.5-27b-int8/text_encoders/qwen3.5_27b_int8_convrot.safetensors" "text encoder"
need "$R/weights/qwen3.5-27b-hf/tokenizer.json" "tokenizer"
need "$R/weights/qwen3.5-27b-hf/config.json" "text encoder config"
need "$R/weights/magi2/vae/magi2_turbo_vae.safetensors" "video VAE"
command -v ffmpeg > /dev/null || { echo "generate.sh: ffmpeg not found" >&2; exit 1; }
[ -n "$audio" ] || audio=$R/weights/stable-audio-open/stable-audio-open-1.0.safetensors
need "$audio" "audio VAE weights (-a)"
mkdir -p "$out"
gpus_free || { echo "generate.sh: a card is in use by another process; not starting" >&2; exit 1; }
echo "generate.sh: $(date +%T) output $out, $steps steps, seed $seed"

echo "== 1/3 text encoder (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" -B "$D/tools/magi2_run/text_encoder.py" --prompt "$prompt" --out "$out/emb.safetensors"
gpus_free || { echo "generate.sh: memory not released after the text encoder" >&2; exit 1; }

echo "== 2/3 strata-magi2 generate (GPUs 0 and 1; progress in $out/generate.log)"
"$BIN" generate "$INDEX" "$out/emb.safetensors" --out "$out/latents.safetensors" --steps "$steps" --seed "$seed" "$@" 2>&1 | tee "$out/generate.log" | grep --line-buffered '^generate:\|^strata-magi2:\|^gpu \|error\|OVER'
gpus_free || { echo "generate.sh: memory not released after generate" >&2; exit 1; }

echo "== 3/3 decode (GPU 0)"
CUDA_VISIBLE_DEVICES=0 "$PY" -B "$D/tools/magi2_run/decode.py" "$out/latents.safetensors" --out "$out/clip.mp4" --audio-model "$audio"
echo "generate.sh: $(date +%T) done: $out/clip.mp4"
