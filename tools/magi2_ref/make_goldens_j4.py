"""Goldens du jalon J4 (forward complet) : taps mHC / adaptateurs et enveloppe de bruit de la chaîne de 40 couches.

Usage (serveur, CPU) : python make_goldens_j4.py [--goldens goldens] [--layers 0,2,39] [--policies port,sandai]
                                                 [--noise-seeds 3] [--noise-sigma 3e-3] [--tol-factor 1.5] [--tol-floor 2e-3] [--skip-noise]
Les entrées / sorties de chaque couche (4 flux), la sortie des adaptateurs (`x_in`) et la vitesse finale sont déjà dans
forward_<policy>.safetensors (J0) ; ce script rejoue le début et la fin du modèle et écrit j4_<policy>.safetensors :
  layer{i}_{mhc_attn, mhc_mlp [N,24] = pre(4)|post(4)|res(4x4 ligne par ligne) arrondis au dtype du flux ; attn_in, mlp_in [N,3072] =
            entrée de branche après mHC ; s2 [N,12288] = flux après la branche attention}  pour i dans --layers
  post_h [N,12288]   sortie des normes finales (lignes texte = 0)
  et pour `port` (sauf --skip-noise) l'enveloppe de bruit de la chaîne :
  chain_noise [K,40], vel_noise [K] : écart L2 relatif à la chaîne `port` d'une chaîne perturbée (bruit relatif gaussien d'écart-type
      sigma sur la sortie de chaque branche attention / MLP-MoE, avant arrondi bf16), K graines ;
  chain_tol [40], vel_tol [1] : max(plancher, facteur x max_k bruit), facteur 1,5 = la tolérance de la chaîne complète d'un moteur C++.
Chaque rejeu est comparé au golden J0 (erreur attendue : 0).
"""
from __future__ import annotations

import argparse
import time

import torch
from safetensors.torch import load_file, save_file

import model as M
from ckpt import Checkpoint
from inputs_demo import tiny_inputs


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def replay(name, ck, inp, cfg, fwd, layers):
    pol = M.Policy.preset(name)
    out = {}
    for i in layers:
        x = (fwd["x_in"] if i == 0 else fwd[f"layer{i - 1}_out"]).to(pol.act)
        ctx = M.Ctx(inp, fwd["rope"], cfg, pol)
        ctx.tap_on = True
        y = M.layer_forward(x, M.LayerWeights(ck, i, cfg), ctx)
        print(f"[{name}] couche {i} rejouée vs golden J0 : L2 rel = {rel(y, fwd[f'layer{i}_out']):.3e}", flush=True)
        for k in ("mhc_attn", "mhc_mlp", "attn_in", "mlp_in", "s2"):
            out[f"layer{i}_{k}"] = ctx.taps[k].float().contiguous().clone()
    x0, rope = M.pre_adapter(inp, ck, cfg)
    print(f"[{name}] adaptateur d'entrée vs x_in J0 : L2 rel = {rel(x0.to(pol.act), fwd['x_in']):.3e} ; rope : {rel(rope, fwd['rope']):.3e}", flush=True)
    taps = {}
    v = M.post_adapter(fwd[f"layer{cfg.num_layers - 1}_out"].to(pol.act), inp, ck, cfg, taps)
    print(f"[{name}] adaptateur de sortie vs vitesse J0 : L2 rel = {rel(v, fwd['velocity']):.3e}", flush=True)
    out["post_h"] = taps["post_h"].contiguous().clone()
    return out


def noisy_chain(ck, inp, cfg, fwd, seed, sigma):
    pol = M.Policy.preset("port")
    g = torch.Generator().manual_seed(seed)
    orig = M.attention_block, M.moe_mlp, M.dense_mlp

    def wrap(f):
        def h(*a, **k):
            y = f(*a, **k)
            return (y.float() * (1 + sigma * torch.randn(y.shape, generator=g))).to(y.dtype)
        return h

    M.attention_block, M.moe_mlp, M.dense_mlp = (wrap(f) for f in orig)
    try:
        x, errs, t0 = fwd["x_in"].to(pol.act), [], time.time()
        for i in range(cfg.num_layers):
            x = M.layer_forward(x, M.LayerWeights(ck, i, cfg), M.Ctx(inp, fwd["rope"], cfg, pol))
            errs.append(rel(x, fwd[f"layer{i}_out"]))
        v = M.post_adapter(x, inp, ck, cfg)
        print(f"[bruit seed {seed}] {time.time() - t0:.0f}s ; couches 0/10/20/30/39 : " + " ".join(f"{errs[i]:.2e}" for i in (0, 10, 20, 30, 39))
              + f" ; vitesse {rel(v, fwd['velocity']):.2e}", flush=True)
        return torch.tensor(errs), rel(v, fwd["velocity"])
    finally:
        M.attention_block, M.moe_mlp, M.dense_mlp = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--policies", default="port,sandai")
    ap.add_argument("--noise-seeds", type=int, default=3)
    ap.add_argument("--noise-sigma", type=float, default=3e-3)
    ap.add_argument("--tol-factor", type=float, default=1.5)
    ap.add_argument("--tol-floor", type=float, default=2e-3)
    ap.add_argument("--skip-noise", action="store_true")
    a = ap.parse_args()
    ck, cfg = Checkpoint(), M.Cfg()
    _, inp = tiny_inputs()
    layers = [int(v) for v in a.layers.split(",")]
    for name in a.policies.split(","):
        fwd = load_file(f"{a.goldens}/forward_{name}.safetensors")
        out = replay(name, ck, inp, cfg, fwd, layers)
        if name == "port" and not a.skip_noise:
            res = [noisy_chain(ck, inp, cfg, fwd, s, a.noise_sigma) for s in range(a.noise_seeds)]
            noise, vel = torch.stack([r[0] for r in res]), torch.tensor([r[1] for r in res])
            out["chain_noise"], out["vel_noise"] = noise.contiguous(), vel.contiguous()
            out["chain_tol"] = torch.clamp(a.tol_factor * noise.max(0).values, min=a.tol_floor).contiguous()
            out["vel_tol"] = torch.clamp(a.tol_factor * vel.max(), min=a.tol_floor).reshape(1).contiguous()
            print(f"chain_tol : " + " ".join(f"{v:.1e}" for v in out["chain_tol"].tolist()), flush=True)
            print(f"vel_tol : {out['vel_tol'].item():.2e}", flush=True)
        save_file(out, f"{a.goldens}/j4_{name}.safetensors")
        print(f"écrit {a.goldens}/j4_{name}.safetensors", flush=True)


if __name__ == "__main__":
    main()
