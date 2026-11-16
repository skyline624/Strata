"""LoRA state normalisation, vendored from studio-sequences `loras.py` (French identifiers kept, see native/__init__.py).

Only the part the engine needs: reading the global alpha of a safetensors header and converting diffusers / ai-toolkit /
lightx2v / kohya key names to the names DiffSynth reads. The LoRA catalogue and cards stay in the brain.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

PREFIXES_H3 = ("blocks.", "transformer_blocks.", "token_refiner.")
# Enveloppes ajoutées par ComfyUI, ai-toolkit (diffusers) ou PEFT autour des noms de couches.
ENVELOPPES = ("diffusion_model.", "transformer.", "base_model.model.")
EN_TETE_MAX = 100 * 1024 * 1024


def _sans_enveloppe(cle: str) -> str:
    for enveloppe in ENVELOPPES:
        if cle.startswith(enveloppe):
            return cle[len(enveloppe) :]
    return cle


def alpha_metadonnees(chemin: Path) -> float | None:
    """Alpha global inscrit dans les métadonnées safetensors (LoRA lightx2v), ou None."""
    with Path(chemin).open("rb") as flux:
        (longueur,) = struct.unpack("<Q", flux.read(8))
        if longueur > EN_TETE_MAX:
            raise ValueError("en-tête safetensors démesuré")
        metadonnees = json.loads(flux.read(longueur)).get("__metadata__") or {}
    try:
        return float(metadonnees["alpha"])
    except (KeyError, TypeError, ValueError):
        return None


def normaliser_etat_lora(etat: dict, alpha: float | None = None) -> dict:
    """Ramène un LoRA H3 au format lu par DiffSynth.

    Les formats à noms diffusers (`transformer_blocks.N.attn.to_q`, ai-toolkit, lightx2v) sont convertis par
    DiffSynth à condition de porter le suffixe PEFT `.default` ; l'alpha (propre à chaque couche façon kohya,
    ou global dans les métadonnées façon lightx2v) est intégré à la matrice B, car la conversion l'ignore.
    """
    etat = {_sans_enveloppe(cle): valeur for cle, valeur in etat.items()}
    if not any(cle.startswith(("transformer_blocks.", "token_refiner.refiner_blocks.")) for cle in etat):
        return etat
    renommages = {
        ".lora_down.weight": ".lora_A.default.weight",
        ".lora_up.weight": ".lora_B.default.weight",
        ".lora_A.weight": ".lora_A.default.weight",
        ".lora_B.weight": ".lora_B.default.weight",
    }
    sortie, alphas = {}, {}
    for cle, valeur in etat.items():
        if cle.endswith(".alpha"):
            alphas[cle.removesuffix(".alpha")] = float(valeur)
            continue
        for ancien, nouveau in renommages.items():
            if cle.endswith(ancien):
                cle = cle.removesuffix(ancien) + nouveau
                break
        sortie[cle] = valeur
    if alpha is not None:
        for cle in sortie:
            if cle.endswith(".lora_A.default.weight"):
                alphas.setdefault(cle.removesuffix(".lora_A.default.weight"), alpha)
    for couche, alpha_couche in alphas.items():
        a, b = f"{couche}.lora_A.default.weight", f"{couche}.lora_B.default.weight"
        if a in sortie and b in sortie:
            sortie[b] = sortie[b] * (alpha_couche / sortie[a].shape[0])
    return sortie
