"""Vendored from studio-sequences (French identifiers kept on purpose, see native/__init__.py).

LoRA à chaud de DiffSynth calculés en place, sans tableau temporaire de la taille de la sortie.

DiffSynth additionne `out + x @ A.T @ B.T` : chaque couche portant un LoRA crée un tableau de la taille de sa
sortie (jusqu'à 3 Go pour une vidéo H3 de 10 s). La carte se remplit, et sous WSL le pilote place alors le
surplus en RAM système sans erreur : tout ralentit. Mesure du 3 octobre 2026 (vidéo de 10 s, Turbo et un LoRA
de personnage) : 85 s de LoRA par pas, 5 s en place, et un pas de 167 s ramené à 82 s. La somme est écrite
directement dans la sortie de la couche (`addmm_`) ; le résultat est le même, à l'arrondi près.
"""

from __future__ import annotations

import torch

_lora_forward_origine = None


def lora_forward_en_place(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """`LoRAHotLoadMixin.lora_forward` sans tableau temporaire ; le calcul d'origine sert hors inférence."""
    en_place = (
        self.lora_merger is None
        and not (torch.is_grad_enabled() and (x.requires_grad or out.requires_grad))
        and out.is_contiguous()
        and out.dtype == x.dtype
    )
    if not en_place:
        return _origine()(self, x, out)
    entree, sortie = x.reshape(-1, x.shape[-1]), out.view(-1, out.shape[-1])
    for lora_a, lora_b in zip(self.lora_A_weights, self.lora_B_weights, strict=True):
        lora_a = lora_a.to(device=x.device, dtype=x.dtype)
        lora_b = lora_b.to(device=x.device, dtype=x.dtype)
        sortie.addmm_(entree @ lora_a.T, lora_b.T)
    return out


def installer() -> None:
    """Remplace le calcul des LoRA à chaud de DiffSynth pour tout le processus (une étape GPU)."""
    from diffsynth.core.vram.layers import LoRAHotLoadMixin

    global _lora_forward_origine
    if LoRAHotLoadMixin.lora_forward is not lora_forward_en_place:
        _lora_forward_origine = LoRAHotLoadMixin.lora_forward
        LoRAHotLoadMixin.lora_forward = lora_forward_en_place


def _origine():
    if _lora_forward_origine is not None:
        return _lora_forward_origine
    from diffsynth.core.vram.layers import LoRAHotLoadMixin

    return LoRAHotLoadMixin.lora_forward
