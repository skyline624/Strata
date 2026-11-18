#!/usr/bin/env bash
# Environnement de l'écoute (analyse de morceaux), séparé de l'environnement principal.
#
#   scripts/installer_ecoute.sh
#
# Crée (ou complète) :
#   runtime/environnements/ecoute   environnement Python 3.12 (torch 2.8.0+cu128, demucs, madmom, essentia,
#                                   transformers, torchcrepe…), versions exactes de scripts/ecoute/exigences.txt
#   runtime/moteurs/msst            code de Music-Source-Separation-Training (Mel-RoFormer) à la révision épinglée,
#                                   ajouté par PYTHONPATH au pilote sequences/moteurs/ecoute_etape.py
#   runtime/moteurs/sources/madmom  madmom et ses modèles, compilés depuis leurs dépôts (aucune version publiée ne
#                                   tourne sous Python 3.12 et numpy 2)
#
# Idempotent : une étape déjà faite (marqueur `.studio/<étape>` à la même révision) est sautée. Les poids se trouvent
# ailleurs : python -m sequences.infrastructure.poids installer --manifeste ecoute.
#
# Construction d'image Docker (ni systemd ni GPU) : ECOUTE_SANS_PLAFOND=1 exécute les étapes sans unité systemd (le
# plafond est alors celui du conteneur), ECOUTE_SANS_GPU=1 saute le contrôle final, qui demande le GPU.
set -euo pipefail

racine="${STUDIO_SEQUENCES_RACINE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exigences="${ECOUTE_EXIGENCES:-$scripts/ecoute/exigences.txt}"
environnement="$racine/runtime/environnements/ecoute"
moteurs="$racine/runtime/moteurs"
code="$moteurs/msst"
madmom="$moteurs/sources/madmom"
python="$environnement/bin/python"
marqueurs="$environnement/.studio"

# --- Révisions épinglées ---------------------------------------------------------------------------
MSST_REVISION=6fdad13686bb7e84d029ec66f9dbe76e65c93ebf
MADMOM_REVISION=27f032e8947204902c675e5e341a3faf5dc86dae # modèles : sous-module 7e3dc1b0
ALLIN1=allin1==1.1.0
LAION_CLAP=laion-clap==1.1.7
INDEX_TORCH=https://download.pytorch.org/whl/cu128

UV="$(command -v uv)" || { echo "outil manquant : uv" >&2; exit 1; }
SANS_PLAFOND="${ECOUTE_SANS_PLAFOND:-0}"
SANS_GPU="${ECOUTE_SANS_GPU:-0}"
outils=(git gcc)
[[ "$SANS_PLAFOND" == 1 ]] || outils+=(systemd-run)
for outil in "${outils[@]}"; do
  command -v "$outil" >/dev/null || { echo "outil manquant : $outil" >&2; exit 1; }
done
[[ -f "$exigences" ]] || { echo "fichier des versions introuvable : $exigences" >&2; exit 1; }
export UV_CACHE_DIR="${ECOUTE_UV_CACHE:-$racine/runtime/cache/uv}"
BUILD_ENV=("UV_CACHE_DIR=$UV_CACHE_DIR" "PATH=/usr/local/bin:/usr/bin:/bin" "HOME=$HOME" "UV_HTTP_TIMEOUT=300"
  "UV_HTTP_RETRIES=10")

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
  systemd-run --user --wait --collect --pipe --quiet --unit="ecoute-${nom}-$$" \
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

# --- 1. Code de MSST (Mel-RoFormer) et sources de madmom ----------------------------------------------
cloner "$code" https://github.com/ZFTurbo/Music-Source-Separation-Training.git "$MSST_REVISION"
cloner "$madmom" https://github.com/CPJKU/madmom.git "$MADMOM_REVISION" oui

# --- 2. Environnement Python et dépendances aux versions exactes ---------------------------------------
if [[ ! -x "$python" ]]; then
  plafonne venv 2G "$UV" venv --python 3.12 "$environnement"
fi
empreinte_exigences="$(sha256sum "$exigences" | cut -c1-16)"
if ! fait dependances "$empreinte_exigences"; then
  reessayer plafonne dependances 8G "$UV" pip install --python "$python" --index-url "$INDEX_TORCH" \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -r "$exigences"
  marquer dependances "$empreinte_exigences"
fi

# --- 3. madmom (compilé, modèles compris), All-In-One et LAION CLAP (sans leurs dépendances) ------------------
if ! fait madmom "$MADMOM_REVISION"; then
  plafonne compilation-madmom 4G "$UV" pip install --python "$python" --no-build-isolation --no-deps \
    --reinstall-package madmom "$madmom"
  marquer madmom "$MADMOM_REVISION"
fi
if ! fait allin1 "$ALLIN1"; then
  reessayer plafonne allin1 2G "$UV" pip install --python "$python" --no-deps "$ALLIN1"
  marquer allin1 "$ALLIN1"
fi
if ! fait laion_clap "$LAION_CLAP"; then
  reessayer plafonne laion-clap 2G "$UV" pip install --python "$python" --no-deps "$LAION_CLAP"
  marquer laion_clap "$LAION_CLAP"
fi

# --- 4. Contrôle d'import (aucune inférence) et relevé des versions -----------------------------------
mkdir -p "$marqueurs"
cat >"$marqueurs/controle.py" <<'PYTHON'
import importlib.metadata as meta, json, os, sys, types
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# All-In-One importe NATTEN au chargement ; le pilote le remplace par sa version PyTorch, ici un simple nom suffit.
natten, fonctions = types.ModuleType("natten"), types.ModuleType("natten.functional")
for nom in ("natten1dqkrpb", "natten1dav", "natten2dqkrpb", "natten2dav"):
    setattr(fonctions, nom, None)
natten.functional = fonctions
sys.modules.update({"natten": natten, "natten.functional": fonctions})
import torch, demucs.apply, essentia.standard, madmom.features.chords, pyloudnorm, torchcrepe, transformers  # noqa
from madmom.models import CHORDS_DCCRF
assert CHORDS_DCCRF, "modèles de madmom absents (sous-module non récupéré)"
from models.bs_roformer.mel_band_roformer import MelBandRoformer  # noqa: F401
# Comme le pilote : allin1/__init__ charge la visualisation (matplotlib), seuls ses sous-modules servent.
import importlib.util
paquet = types.ModuleType("allin1")
paquet.__path__ = list(importlib.util.find_spec("allin1").submodule_search_locations)
sys.modules["allin1"] = paquet
import allin1.models.allinone, allin1.postprocessing  # noqa: F401,E401
# laion_clap télécharge des tokenizers à son import : le pilote les remplace ; ici, seule sa présence est vérifiée.
assert importlib.util.find_spec("laion_clap"), "laion_clap absent"
versions = {"python": sys.version.split()[0], "cuda_torch": torch.version.cuda}
for paquet in ("torch", "torchaudio", "demucs", "madmom", "essentia-tensorflow", "transformers", "torchcrepe",
               "allin1", "laion-clap", "numpy", "librosa"):
    try:
        versions[paquet] = meta.version(paquet)
    except meta.PackageNotFoundError:
        versions[paquet] = None
if sys.argv[2] == "gpu":
    assert torch.cuda.is_available(), "CUDA indisponible"
    versions["capacite"] = list(torch.cuda.get_device_capability())
with open(sys.argv[1], "w", encoding="utf-8") as sortie:
    json.dump(versions, sortie, indent=2)
print(json.dumps(versions, indent=2))
PYTHON
controle() {
  /usr/bin/env PYTHONPATH="$code" "$python" -s - "$marqueurs/versions.json" "$1" <"$marqueurs/controle.py"
}
if [[ "$SANS_GPU" == 1 ]]; then
  controle sans
  echo "Environnement de l'écoute construit : $python (code MSST : $code). Contrôle GPU : relancer sans ECOUTE_SANS_GPU."
  exit 0
fi
controle gpu
echo "Environnement de l'écoute prêt : $python (code MSST : $code)."
