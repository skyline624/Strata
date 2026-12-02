"""Erreur d'UNE couche à entrée identique (l'entrée est la sortie fp32 « exact » de la couche précédente).

Mesure la sensibilité numérique propre à chaque couche pour les politiques bf16 (`sandai`, `port` = W8A8 denses /
W8A16 experts), sans l'amplification de la chaîne. Lit goldens/forward_exact.safetensors (make_goldens.py d'abord).
Usage : python layerwise_precision.py [goldens]
"""
import json
import sys
import time

import torch
from safetensors.torch import load_file

import model as M
from ckpt import Checkpoint
from inputs_demo import tiny_inputs

d = sys.argv[1] if len(sys.argv) > 1 else "goldens"
g = load_file(f"{d}/forward_exact.safetensors")
_, inp = tiny_inputs()
ck, cfg = Checkpoint(), M.Cfg()
rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
rep = {}
t0 = time.time()
for name in ("sandai", "port"):
    pol, rows = M.Policy.preset(name), {}
    for i in range(cfg.num_layers):
        x_in = (g["x_in"] if i == 0 else g[f"layer{i - 1}_out"]).to(pol.act)
        ctx = M.Ctx(inp, g["rope"], cfg, pol)
        ctx.tap_on = True
        out = M.layer_forward(x_in, M.LayerWeights(ck, i, cfg), ctx)
        row = {"rel_l2": rel(out, g[f"layer{i}_out"]), "max_abs_over_ref_max": float((out.float() - g[f"layer{i}_out"]).abs().max() / g[f"layer{i}_out"].abs().max())}
        if "router_idx" in ctx.taps:
            a, b = ctx.taps["router_idx"].sort(-1).values, g.get(f"layer{i}_router_idx")
            if b is not None:
                row["router_set_equal"] = float((a == b.sort(-1).values).all(-1).float().mean())
        rows[i] = row
        print(name, i, row, f"{time.time() - t0:.0f}s", flush=True)
    rep[name] = rows
    json.dump(rep, open(f"{d}/report_layerwise.json", "w"), indent=1)
