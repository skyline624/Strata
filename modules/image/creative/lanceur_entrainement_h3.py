"""Lance le script d'entraînement H3 de DiffSynth avec les placements mémoire éprouvés par la génération.

    python lanceur_entrainement_h3.py <arguments du script entrainement_h3.py>

Le script officiel décharge sur disque avec `clear_parameters`, ce que refusent les couches int8
pré-quantifiées de l'encodeur Qwen3-VL. On reprend donc, pour les modèles déchargés, le placement utilisé par la
génération (poids lus depuis le disque, calcul sur le GPU, sans vidage des paramètres) et une limite de VRAM
tirée de la mémoire libre. Comme en génération, les modèles dont DiffSynth gère lui-même la mémoire ne sont
jamais déplacés en bloc sur le GPU (leurs poids restent sur disque jusqu'au calcul). Sur deux cartes (torchrun),
chaque processus garde une copie du DiT et les clips sont répartis (`ouvrir_groupe`). Le script est ensuite exécuté
inchangé.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

# Deux cartes (torchrun) : chaque processus ne voit que sa carte, avant d'importer torch. Un simple set_device ne
# vaut que pour le fil principal : les fils de Gloo, quand DDP synchronise les poids, ouvraient sur la carte 0 un
# contexte de 256 Mo, de quoi la faire déborder au 7e pas (24/10). accelerate y lit alors la carte locale 0.
if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    _rang = int(os.environ["LOCAL_RANK"])
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")[_rang]
    os.environ["LOCAL_RANK"] = "0"

import torch  # noqa: E402
from diffsynth.diffusion import training_module  # noqa: E402
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline  # noqa: E402

SCRIPT = Path(__file__).with_name("entrainement_h3.py")
MARGE_VRAM_GIO = 2.0

_placement_d_origine = training_module.DiffusionTrainingModule.parse_vram_config
_fabrique_d_origine = MiniMaxH3Pipeline.from_pretrained


def _placement(self, fp8=False, offload=False, device="cpu"):
    if not offload:
        return _placement_d_origine(self, fp8=fp8, offload=offload, device=device)
    return {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": "disk",
        "onload_device": "disk",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": device,
        "computation_dtype": torch.bfloat16,
        "computation_device": device,
    }


def _fabrique(*args, vram_limit=None, **kwargs):
    configs = kwargs.get("model_configs") or []
    if vram_limit is None and torch.cuda.is_available() and any(c.offload_device == "disk" for c in configs):
        libre, _ = torch.cuda.mem_get_info()
        vram_limit = libre / 1024**3 - MARGE_VRAM_GIO
    return _fabrique_d_origine(*args, vram_limit=vram_limit, **kwargs)


def _deplacement(self, *args, **kwargs):
    """Déplace le pipeline, sauf les modèles gérés par DiffSynth (poids sur disque, montés couche par couche)."""
    device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
    if device is not None:
        self.device = device
    if dtype is not None:
        self.torch_dtype = dtype
    for enfant in self.children():
        if not getattr(enfant, "vram_management_enabled", False):
            enfant.to(*args, **kwargs)
    return self


def ouvrir_groupe() -> None:
    """Deux cartes (torchrun) : ouvre le groupe d'échange par Gloo, via l'hôte. NCCL voudrait 34 Mo de /dev/shm par
    processus et le conteneur n'en a que 64 ; seuls les poids du LoRA s'échangent, en quelques dizaines de
    millisecondes par pas (mesuré le 23/10). accelerate reprend le groupe déjà ouvert."""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        torch.distributed.init_process_group("gloo")


def main() -> None:
    ouvrir_groupe()
    training_module.DiffusionTrainingModule.parse_vram_config = _placement
    MiniMaxH3Pipeline.from_pretrained = staticmethod(_fabrique)
    MiniMaxH3Pipeline.to = _deplacement
    sys.argv = [str(SCRIPT), *sys.argv[1:]]
    runpy.run_path(str(SCRIPT), run_name="__main__")


if __name__ == "__main__":
    main()
