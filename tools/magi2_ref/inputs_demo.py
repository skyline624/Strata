"""Entrées déterministes du cas minuscule (partagé par make_goldens.py et sandai_check.py)."""
import torch

from model import build_inputs

T, H, W = 2, 4, 4  # tokens video : 32 (patch 1x1x1)
LA, LT = 9, 8  # audio : ref = (9-1)//8+1 = 2 -> échelle temporelle 1/8 ; texte : 8 tokens
T_INT = 731  # timestep entier envoyé au modèle = int(sigma*1000)


def tiny_inputs(seed: int = 0, with_ref_image: bool = False):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(48, T, H, W, generator=g)
    audio = torch.randn(LA, 64, generator=g)
    text = torch.randn(LT, 5120, generator=g)
    refs = []
    if with_ref_image:
        refs = [(torch.randn(48, 1, 2, 3, generator=g), torch.randn(5120, generator=g))]
    return (video, audio, text, T_INT, refs), build_inputs(video, audio, text, T_INT, refs)
