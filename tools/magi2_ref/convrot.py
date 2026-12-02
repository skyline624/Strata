"""ConvRot int8 : déquantification et linéaire, comme comfy-kitchen / le port ComfyUI.

Format (voir docs/magi2/etude-magi2.md section 3) :
  weight       int8  [out, in]  (ou [E, out, in] pour les banques d'experts)
  weight_scale fp32  [out, 1]   (ou [E, out, 1])
  comfy_quant  uint8 JSON : {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,...}
  W_rot[o, G, :] = W[o, G, :] @ H^T par bloc G de g colonnes ; scale[o] = max|W_rot[o,:]| / 127
  q = clamp(round(W_rot / scale), -128, 127).
H = kron(H4, ..., H4) / sqrt(g), symétrique et orthonormée (H @ H = I), donc W = W_rot @ H par bloc.

Modes de calcul de y = x @ W^T depuis (q, scale), x non tourné :
  exact : fp32 partout, y = (x_blocs @ H) @ (q * s)^T                     (mode a)
  w8a8  : x_rot quantifié par ligne (token) sur tout K en int8, produit int8 x int8 accumulé
          exactement, puis * s_x * s_w. C'est int8_linear de comfy-kitchen  (mode b, dense)
  w8a16 : x_rot fp32 coupé en hi+lo bf16, produit avec q (converti exactement) accumulé en fp32,
          puis * s_w. C'est le chemin des experts routés du port ComfyUI     (mode b', experts)
  bf16  : W déquantifiée arrondie en bf16, x en bf16, F.linear bf16. Sert uniquement à comparer
          au module SandAI (dont les poids sont bf16) ; ce n'est pas le chemin du checkpoint.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

MODES = ("exact", "w8a8", "w8a16", "bf16")

_H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
_H_CACHE: dict[int, torch.Tensor] = {}


def hadamard(g: int) -> torch.Tensor:
    """H régulière normalisée [g, g] fp32 (g puissance de 4). Symétrique, H @ H = I."""
    if g in _H_CACHE:
        return _H_CACHE[g]
    if g < 4 or round(math.log(g, 4)) != math.log(g, 4):
        raise ValueError(f"g doit être une puissance de 4 (>= 4), reçu {g}")
    h4 = torch.tensor(_H4, dtype=torch.float32)
    h = h4
    cur = 4
    while cur < g:
        h = torch.kron(h, h4)
        cur *= 4
    h = h / math.sqrt(g)
    _H_CACHE[g] = h
    return h


def group_size_for(in_features: int) -> int:
    """Plus grand g de (256, 64, 16, 4) qui divise in_features (règle de quantize_int8_convrot_weight)."""
    for g in (256, 64, 16, 4):
        if in_features % g == 0:
            return g
    raise ValueError(f"aucun groupe ConvRot ne divise {in_features}")


def parse_comfy_quant(t: torch.Tensor) -> dict:
    """Décode le tenseur uint8 `comfy_quant` en dict."""
    return json.loads(bytes(t.to(torch.uint8).tolist()).decode("utf-8"))


def rotate_blocks(x: torch.Tensor, g: int) -> torch.Tensor:
    """x[..., K] -> x_rot : chaque bloc de g colonnes multiplié par H (H symétrique)."""
    k = x.shape[-1]
    assert k % g == 0, (k, g)
    h = hadamard(g).to(device=x.device, dtype=x.dtype)
    return (x.reshape(*x.shape[:-1], k // g, g) @ h).reshape(x.shape)


def dequantize(q: torch.Tensor, scale: torch.Tensor, g: int) -> torch.Tensor:
    """(q int8 [..., out, in], scale [..., out, 1]) -> W fp32 [..., out, in] dans la base d'origine."""
    w_rot = q.float() * scale.float()
    return rotate_blocks(w_rot, g)  # W = W_rot @ H par bloc (H^T = H)


def quantize_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantification int8 par ligne, comme quantize_int8_rowwise de comfy-kitchen."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = (amax.float() / 127.0).clamp(min=1e-30)
    # division dans le dtype de x (bf16 si x est bf16) comme _round_int8(x / scale) de comfy-kitchen
    q = (x / scale.to(x.dtype)).round().clamp(-128, 127).to(torch.int8)
    return q, scale


def int8_matmul_exact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a int8 [M,K] @ b int8 [K,N] -> int32 exact (calculé en float64 : |acc| < 2^53, sinon exact aussi)."""
    return (a.double() @ b.double()).round().to(torch.int64)


@dataclass
class ConvRotLinear:
    """Un linéaire int8 ConvRot [out, in] (ou une tranche d'une banque)."""

    q: torch.Tensor  # int8 [out, in]
    scale: torch.Tensor  # fp32 [out, 1]
    g: int

    @property
    def out_features(self) -> int:
        return self.q.shape[0]

    @property
    def in_features(self) -> int:
        return self.q.shape[1]

    def dequantized(self) -> torch.Tensor:
        return dequantize(self.q, self.scale, self.g)

    def __call__(self, x: torch.Tensor, mode: str = "exact", out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """y = x @ W^T. x [..., in] quelconque ; calcul selon `mode` ; résultat en out_dtype."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if mode == "exact":
            xr = rotate_blocks(x2.float(), self.g)
            y = xr @ (self.q.float() * self.scale.float()).T
        elif mode == "w8a8":
            # comfy-kitchen int8_linear : rotation dans le dtype de x (bf16 pour le port), puis quantif. par ligne
            xr = rotate_blocks(x2, self.g)
            xq, sx = quantize_rowwise(xr)
            acc = int8_matmul_exact(xq, self.q.T)
            y = acc.float() * sx * self.scale.float().reshape(1, -1)
        elif mode == "w8a16":
            xr = rotate_blocks(x2.float(), self.g)
            hi = xr.to(torch.bfloat16)
            lo = (xr - hi.float()).to(torch.bfloat16)
            qt = self.q.T.float()  # |q| <= 128, exact en bf16 comme en fp32
            acc = hi.float() @ qt + lo.float() @ qt
            y = acc * self.scale.float().reshape(1, -1)
        elif mode == "bf16":
            w = self.dequantized().to(torch.bfloat16)
            y = F.linear(x2.to(torch.bfloat16), w)
        else:
            raise ValueError(mode)
        return y.reshape(*lead, -1).to(out_dtype)
