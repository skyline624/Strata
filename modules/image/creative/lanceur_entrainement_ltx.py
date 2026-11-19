"""Lance le script d'entraînement LTX‑2 de DiffSynth avec les placements mémoire éprouvés par la génération.

    python lanceur_entrainement_ltx.py <arguments du script entrainement_ltx.py>
    python -m torch.distributed.run --standalone --nproc_per_node 2 lanceur_entrainement_ltx.py <arguments>

Comme pour H3 (lanceur_entrainement_h3.py) : les modèles déchargés sont lus depuis le disque et calculés sur le GPU,
sans vidage des paramètres, sous une limite de VRAM tirée de la mémoire libre. Gemma, dont les blocs non récursifs
contiennent des couches int8 et leur carte du disque, est copié pour le calcul comme en génération
(ltx_diffsynth : les lecteurs safe_open restent partagés).

Sur deux cartes, chaque processus garde une copie du DiT et les images sont réparties (DDP) : NCCL voudrait 34 Mo
de /dev/shm par processus et le conteneur n'en a que 64, l'échange des poids du LoRA passe donc par Gloo, via l'hôte
(quelques dizaines de millisecondes par pas, mesuré le 23/10). Le script est ensuite exécuté inchangé.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

# Comme pour H3 : chaque processus ne voit que sa carte, avant d'importer torch (les fils de Gloo ouvriraient sinon
# un contexte sur la carte 0).
if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    _rang = int(os.environ["LOCAL_RANK"])
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[_rang]
    os.environ["LOCAL_RANK"] = "0"

import torch  # noqa: E402
from diffsynth.core.vram.disk_map import DiskMap  # noqa: E402
from diffsynth.core.vram.layers import AutoWrappedQuantizedModule  # noqa: E402
from diffsynth.diffusion import training_module  # noqa: E402
from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline  # noqa: E402

from serveur_ia_video.ltx import _share_disk_maps, _copy_quantized_layer
from lanceur_entrainement_h3 import (  # noqa: E402
    _deplacement,
    _placement,
    ouvrir_groupe,
)

SCRIPT = Path(__file__).with_name("entrainement_ltx.py")

_fabrique_d_origine = LTX2AudioVideoPipeline.from_pretrained


def _fabrique(*args, vram_limit=None, **kwargs):
    configs = kwargs.get("model_configs") or []
    if vram_limit is None and torch.cuda.is_available() and any(c.offload_device == "disk" for c in configs):
        libre, _ = torch.cuda.mem_get_info()
        # Les activations et les logits de Gemma sont alloués après le placement des poids.
        vram_limit = libre / 1024**3 - 6.0
    return _fabrique_d_origine(*args, vram_limit=vram_limit, **kwargs)


def main() -> None:
    ouvrir_groupe()
    DiskMap.__deepcopy__ = _share_disk_maps
    AutoWrappedQuantizedModule.__deepcopy__ = _copy_quantized_layer
    training_module.DiffusionTrainingModule.parse_vram_config = _placement
    LTX2AudioVideoPipeline.from_pretrained = staticmethod(_fabrique)
    LTX2AudioVideoPipeline.to = _deplacement
    sys.argv = [str(SCRIPT), *sys.argv[1:]]
    runpy.run_path(str(SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
