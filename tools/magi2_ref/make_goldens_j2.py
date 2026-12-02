"""Goldens du jalon J2 : entrée de la branche MLP/MoE (après pre_norm) et quelques taps intermédiaires, par politique.

Usage (serveur, CPU) : python make_goldens_j2.py [--goldens goldens] [--layers 0,2,39] [--policies port,sandai]
Lit forward_<policy>.safetensors (entrée de chaque couche = layer{i-1}_out, x_in pour la couche 0), rejoue la couche i
avec les taps activés, vérifie que mlp_out redonne le golden existant, écrit j2_<policy>.safetensors :
  layer{i}_mlp_h (entrée MLP après pre_norm, valeurs bf16 stockées en fp32), layer{i}_mlp_up / _mlp_act (couches denses)
"""
from __future__ import annotations

import argparse

import torch
from safetensors.torch import load_file, save_file

import model as M
from ckpt import Checkpoint
from inputs_demo import tiny_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--policies", default="port,sandai")
    a = ap.parse_args()
    ck = Checkpoint()
    _, inp = tiny_inputs()
    cfg = M.Cfg()
    for name in a.policies.split(","):
        pol = M.Policy.preset(name)
        fwd = load_file(f"{a.goldens}/forward_{name}.safetensors")
        out = {}
        for i in (int(v) for v in a.layers.split(",")):
            x = (fwd["x_in"] if i == 0 else fwd[f"layer{i - 1}_out"]).to(pol.act)
            ctx = M.Ctx(inp, fwd["rope"], cfg, pol)
            ctx.tap_on = True
            M.layer_forward(x, M.LayerWeights(ck, i, cfg), ctx)
            ref = fwd[f"layer{i}_mlp_out"]
            err = float((ctx.taps["mlp_out"] - ref).norm() / ref.norm())
            print(f"[{name}] couche {i}: mlp_out rejoué vs golden, L2 rel = {err:.3e}", flush=True)
            for k in ("mlp_h", "mlp_up", "mlp_act"):
                if k in ctx.taps:
                    out[f"layer{i}_{k}"] = ctx.taps[k].contiguous().clone()
        save_file(out, f"{a.goldens}/j2_{name}.safetensors")


if __name__ == "__main__":
    main()
