#!/usr/bin/env bash
# Environnement natif de TRELLIS.2 (image → modèle 3D GLB), séparé de l'environnement principal.
#
#   scripts/installer_trellis2.sh
#
# Crée (ou complète) :
#   runtime/environnements/trellis2   environnement Python 3.12 (torch 2.8.0+cu128, flash-attn 2.8.3)
#   runtime/moteurs/trellis2          code de TRELLIS.2 à la révision épinglée (utilisé par PYTHONPATH)
#   runtime/moteurs/sources/…         sources des extensions CUDA compilées pour sm_86
#
# Tout est épinglé (commits, versions, empreinte de la roue flash-attn). Le script est idempotent : une
# étape déjà faite (marqueur `.studio/<étape>` à la même révision) est sautée. Les étapes lourdes
# (téléchargements, compilations) tournent sous plafond mémoire systemd, sans swap.
# Les poids se trouvent ailleurs : python -m sequences.infrastructure.poids installer --manifeste trellis2.
#
# Construction d'image Docker (ni systemd ni GPU) : TRELLIS2_SANS_PLAFOND=1 exécute les étapes sans unité
# systemd (le plafond est alors celui du conteneur), TRELLIS2_SANS_GPU=1 saute le contrôle final, qui demande
# le GPU et se lance ensuite dans le conteneur.
set -euo pipefail

racine="${STUDIO_SEQUENCES_RACINE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
environnement="$racine/runtime/environnements/trellis2"
moteurs="$racine/runtime/moteurs"
code="$moteurs/trellis2"
sources="$moteurs/sources"
python="$environnement/bin/python"
marqueurs="$environnement/.studio"

# --- Révisions épinglées ---------------------------------------------------------------------------
TRELLIS2_REVISION=75fbf0183001ed9876c8dbb35de6b68552ee08bd
NVDIFFRAST_REVISION=253ac4fcea7de5f396371124af597e6cc957bfae # v0.4.0
NVDIFFREC_REVISION=b296927cc7fd01c2ac1087c8065c4d7248f72da4  # branche renderutils
CUMESH_REVISION=12289e1062f0603f2f0d0771b02e1395d247f26f
FLEXGEMM_REVISION=6dd94a859c26ee8246888502eada3dd8ad85532e
UTILS3D_REVISION=9a4eb15e4021b67b12c460c7057d642626897ec8
TORCH=(torch==2.8.0+cu128 torchvision==0.23.0+cu128)
INDEX_TORCH=https://download.pytorch.org/whl/cu128
FLASH_ATTN_ROUE=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
FLASH_ATTN_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${FLASH_ATTN_ROUE}"
FLASH_ATTN_SHA256=f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb
# Dépendances pures (sans gradio, tensorboard, lpips ni pillow-simd, inutiles à l'inférence).
DEPENDANCES=(
  setuptools==80.9.0 wheel==0.45.1 packaging==25.0 ninja==1.13.0 numpy==2.2.6
  imageio==2.37.0 imageio-ffmpeg==0.6.0 tqdm==4.67.1 easydict==1.13 opencv-python-headless==4.12.0.88
  trimesh==4.8.3 transformers==4.57.6 zstandard==0.25.0 kornia==0.8.1 timm==1.0.20 pillow==11.3.0
  plyfile==1.1.2 einops==0.8.1 "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@${UTILS3D_REVISION}"
)

# --- Chaîne de compilation --------------------------------------------------------------------------
CUDA_HOME="${CUDA_HOME_TRELLIS2:-/usr/local/cuda-12.9}"
UV="$(command -v uv)" || { echo "outil manquant : uv" >&2; exit 1; }
SANS_PLAFOND="${TRELLIS2_SANS_PLAFOND:-0}"
SANS_GPU="${TRELLIS2_SANS_GPU:-0}"
outils=(git curl sha256sum)
[[ "$SANS_PLAFOND" == 1 ]] || outils+=(systemd-run)
[[ "$SANS_GPU" == 1 ]] || outils+=(nvidia-smi)
for outil in "${outils[@]}"; do
  command -v "$outil" >/dev/null || { echo "outil manquant : $outil" >&2; exit 1; }
done
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "nvcc introuvable sous $CUDA_HOME (CUDA 12.8 ou plus récent requis)" >&2; exit 1; }
# Cache propre au studio (et non celui, éventuel, de l'environnement appelant).
export UV_CACHE_DIR="${TRELLIS2_UV_CACHE:-$racine/runtime/cache/uv}"
# Plafonds réglables quand d'autres calculs tournent (ex. TRELLIS2_PLAFOND_COMPILATION=6G TRELLIS2_MAX_JOBS=2).
PLAFOND_COMPILATION="${TRELLIS2_PLAFOND_COMPILATION:-12G}"
JOBS="${TRELLIS2_MAX_JOBS:-4}"
BUILD_ENV=(
  "UV_CACHE_DIR=$UV_CACHE_DIR" "CUDA_HOME=$CUDA_HOME" "PATH=$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
  "TORCH_CUDA_ARCH_LIST=8.6" "MAX_JOBS=$JOBS" "HOME=$HOME" "UV_HTTP_TIMEOUT=300" "UV_HTTP_RETRIES=10"
)

# Exécute une commande sous plafond mémoire (unité systemd utilisateur éphémère, sans swap).
plafonne() {
  local nom=$1 memoire=$2
  shift 2
  if [[ "$SANS_PLAFOND" == 1 ]]; then
    echo "→ $nom (sans plafond systemd)"
    (cd "$racine" && /usr/bin/env "${BUILD_ENV[@]}" "$@" </dev/null)
    return
  fi
  echo "→ $nom (plafond $memoire)"
  systemd-run --user --wait --collect --pipe --quiet --unit="trellis2-${nom}-$$" \
    -p MemoryMax="$memoire" -p MemorySwapMax=0 --working-directory="$racine" \
    /usr/bin/env "${BUILD_ENV[@]}" "$@" </dev/null
}

# Le réseau est parfois instable : une étape de téléchargement est retentée (les caches gardent l'acquis).
reessayer() {
  local essai
  for essai in 1 2 3 4 5; do
    "$@" && return 0
    echo "échec de l'essai $essai ; nouvel essai dans 30 s" >&2
    sleep 30
  done
  return 1
}

fait() { [[ -f "$marqueurs/$1" && "$(cat "$marqueurs/$1")" == "$2" ]]; }
marquer() { mkdir -p "$marqueurs" && printf '%s' "$2" >"$marqueurs/$1"; }

# Dépôt git à une révision exacte, récupéré sans historique ; jamais écrasé s'il n'est pas un dépôt.
cloner() {
  local dossier=$1 url=$2 revision=$3 sous_modules=${4:-non}
  if [[ -e "$dossier" && ! -d "$dossier/.git" ]]; then
    echo "$dossier existe mais n'est pas un dépôt git ; rien n'est remplacé" >&2
    exit 1
  fi
  if [[ ! -d "$dossier/.git" ]]; then
    mkdir -p "$dossier"
    git -C "$dossier" init -q
    git -C "$dossier" remote add origin "$url"
  fi
  if [[ "$(git -C "$dossier" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$revision" ]]; then
    reessayer plafonne "git-$(basename "$dossier")" 4G git -C "$dossier" fetch --depth 1 origin "$revision"
    git -C "$dossier" checkout -q --detach "$revision"
  fi
  if [[ "$sous_modules" == oui ]]; then
    reessayer plafonne "sous-modules-$(basename "$dossier")" 4G \
      git -C "$dossier" submodule update --init --recursive --depth 1
  fi
}

# --- 1. Code de TRELLIS.2 et sources des extensions --------------------------------------------------
cloner "$code" https://github.com/microsoft/TRELLIS.2.git "$TRELLIS2_REVISION" oui
cloner "$sources/nvdiffrast" https://github.com/NVlabs/nvdiffrast.git "$NVDIFFRAST_REVISION"
cloner "$sources/nvdiffrec" https://github.com/JeffreyXiang/nvdiffrec.git "$NVDIFFREC_REVISION"
cloner "$sources/CuMesh" https://github.com/JeffreyXiang/CuMesh.git "$CUMESH_REVISION" oui
cloner "$sources/FlexGEMM" https://github.com/JeffreyXiang/FlexGEMM.git "$FLEXGEMM_REVISION" oui

# --- 2. Environnement Python et torch -----------------------------------------------------------------
if [[ ! -x "$python" ]]; then
  plafonne venv 2G "$UV" venv --python 3.12 "$environnement"
fi
contraintes="$environnement/contraintes.txt"
printf '%s\n' "${TORCH[@]}" >"$contraintes"
if ! "$python" -c "import sys, torch, torchvision; sys.exit(torch.__version__ != '2.8.0+cu128')" 2>/dev/null; then
  reessayer plafonne torch 8G "$UV" pip install --python "$python" --index-url "$INDEX_TORCH" "${TORCH[@]}"
fi
"$python" -c "import torch, sys; sys.exit(0 if torch._C._GLIBCXX_USE_CXX11_ABI else 1)" \
  || { echo "torch n'utilise pas l'ABI C++11 : la roue flash-attn cxx11abiTRUE ne convient pas" >&2; exit 1; }

# --- 3. flash-attn (roue officielle vérifiée par empreinte) ------------------------------------------
if ! fait flash_attn "$FLASH_ATTN_SHA256"; then
  roues="$moteurs/roues"
  mkdir -p "$roues"
  if [[ ! -f "$roues/$FLASH_ATTN_ROUE" ]] || ! echo "$FLASH_ATTN_SHA256  $roues/$FLASH_ATTN_ROUE" | sha256sum -c --quiet; then
    reessayer plafonne roue-flash-attn 2G curl -fsSL --retry 5 -C - -o "$roues/.${FLASH_ATTN_ROUE}.partiel" "$FLASH_ATTN_URL"
    echo "$FLASH_ATTN_SHA256  $roues/.${FLASH_ATTN_ROUE}.partiel" | sha256sum -c --quiet \
      || { echo "roue flash-attn : empreinte non conforme, refusée" >&2; rm -f "$roues/.${FLASH_ATTN_ROUE}.partiel"; exit 1; }
    mv "$roues/.${FLASH_ATTN_ROUE}.partiel" "$roues/$FLASH_ATTN_ROUE"
  fi
  plafonne flash-attn 4G "$UV" pip install --python "$python" --no-deps "$roues/$FLASH_ATTN_ROUE"
  marquer flash_attn "$FLASH_ATTN_SHA256"
fi

# --- 4. Dépendances pures (torch contraint : rien ne peut le remplacer) -----------------------------
empreinte_dependances="$(printf '%s\n' "${DEPENDANCES[@]}" | sha256sum | cut -c1-16)"
if ! fait dependances "$empreinte_dependances"; then
  reessayer plafonne dependances 6G "$UV" pip install --python "$python" -c "$contraintes" "${DEPENDANCES[@]}"
  marquer dependances "$empreinte_dependances"
fi

# --- 5. Extensions CUDA compilées (sm_86, CUDA 12.9) ---------------------------------------------------
compiler() {
  local nom=$1 dossier=$2 revision=$3
  fait "$nom" "$revision" && return
  plafonne "compilation-$nom" "$PLAFOND_COMPILATION" "$UV" pip install --python "$python" --no-build-isolation --no-deps \
    --reinstall-package "$nom" "$dossier"
  marquer "$nom" "$revision"
}
compiler nvdiffrast "$sources/nvdiffrast" "$NVDIFFRAST_REVISION"
compiler nvdiffrec_render "$sources/nvdiffrec" "$NVDIFFREC_REVISION"
compiler cumesh "$sources/CuMesh" "$CUMESH_REVISION"
compiler flex_gemm "$sources/FlexGEMM" "$FLEXGEMM_REVISION"
compiler o_voxel "$code/o-voxel" "$TRELLIS2_REVISION"

# --- 6. Contrôle d'import (aucune inférence) et relevé des versions -----------------------------------
mkdir -p "$marqueurs"
cat >"$marqueurs/controle.py" <<'EOF'
import importlib.metadata as meta, json, sys
import torch, flash_attn, nvdiffrast.torch, cumesh, flex_gemm, o_voxel
from trellis2.pipelines import trellis2_image_to_3d  # noqa: F401
assert torch.cuda.is_available(), "CUDA indisponible"
capacite = torch.cuda.get_device_capability()
paquets = ["torch", "torchvision", "flash_attn", "nvdiffrast", "nvdiffrec_render", "cumesh", "flex_gemm",
           "o_voxel", "transformers", "utils3d", "trimesh", "numpy"]
versions = {"python": sys.version.split()[0], "cuda_torch": torch.version.cuda, "capacite": list(capacite)}
for paquet in paquets:
    try:
        versions[paquet] = meta.version(paquet)
    except meta.PackageNotFoundError:
        versions[paquet] = None
with open(sys.argv[1], "w", encoding="utf-8") as sortie:
    json.dump(versions, sortie, indent=2)
print(json.dumps(versions, indent=2))
if tuple(capacite) < (8, 0):
    sys.exit("carte graphique trop ancienne pour flash-attn (capacité 8.0 requise)")
EOF
if [[ "$SANS_GPU" == 1 ]]; then
  echo "Environnement TRELLIS.2 construit : $python (code : $code). Contrôle GPU à lancer ensuite : $marqueurs/controle.py"
  exit 0
fi
plafonne controle 8G /usr/bin/env PYTHONPATH="$code" ATTN_BACKEND=flash_attn SPARSE_ATTN_BACKEND=flash_attn \
  SPARSE_CONV_BACKEND=flex_gemm HF_HUB_OFFLINE=1 "$python" "$marqueurs/controle.py" "$environnement/versions.json"
echo "Environnement TRELLIS.2 prêt : $python (code : $code)."
