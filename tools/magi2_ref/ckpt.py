"""Accès paresseux aux safetensors int8 ConvRot de MAGI-2 preview (un tenseur / une tranche à la fois)."""
from __future__ import annotations

import json
import os

import torch
from safetensors import safe_open

from convrot import ConvRotLinear, parse_comfy_quant

DEFAULT_ROOT = "/mnt/donnees/serveur-ia-dev/magi2/weights/magi2/diffusion_models"
INDEX = "magi2_preview_int8_convrot.safetensors.index.json"


class Checkpoint:
    def __init__(self, root: str | None = None):
        self.root = root or os.environ.get("MAGI2_WEIGHTS", DEFAULT_ROOT)
        with open(os.path.join(self.root, INDEX)) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._files: dict[str, object] = {}

    def _file(self, key: str):
        fn = self.weight_map[key]
        if fn not in self._files:
            self._files[fn] = safe_open(os.path.join(self.root, fn), framework="pt", device="cpu")
        return self._files[fn]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def tensor(self, key: str) -> torch.Tensor:
        return self._file(key).get_tensor(key)

    def rows(self, key: str, start: int, stop: int) -> torch.Tensor:
        """Tranche [start:stop] sur la dimension 0, sans lire le reste du tenseur."""
        return self._file(key).get_slice(key)[start:stop]

    def group_size(self, prefix: str) -> int:
        meta = parse_comfy_quant(self.tensor(prefix + ".comfy_quant"))
        assert meta.get("format") == "int8_tensorwise" and meta.get("convrot"), meta
        return int(meta["convrot_groupsize"])

    def linear(self, prefix: str) -> ConvRotLinear:
        """Linéaire int8 ConvRot [out, in] complet : <prefix>.weight / .weight_scale / .comfy_quant."""
        return ConvRotLinear(self.tensor(prefix + ".weight"), self.tensor(prefix + ".weight_scale"), self.group_size(prefix))


class ExpertBank:
    """Banque d'experts routés d'une couche MoE : <prefix>.{gate,up,down}_proj, [3072, out, in] int8.

    Index global d'expert = tête * 256 + e. Un seul expert est lu à la fois (get_slice).
    """

    def __init__(self, ck: Checkpoint, prefix: str):
        self.ck, self.prefix = ck, prefix
        self.g = {n: ck.group_size(f"{prefix}.{n}_proj") for n in ("gate", "up", "down")}

    def expert(self, name: str, idx: int) -> ConvRotLinear:
        p = f"{self.prefix}.{name}_proj"
        q = self.ck.rows(p + ".weight", idx, idx + 1)[0]
        s = self.ck.rows(p + ".weight_scale", idx, idx + 1)[0]
        return ConvRotLinear(q, s, self.g[name])
