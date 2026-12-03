"""Goldens du jalon J5 : la branche uncond du cas minuscule et un pas complet avec CFG.

Usage (serveur, CPU) : python make_goldens_j5.py [--goldens goldens] [--sandai sandai/inference/pipeline/sampler.py]     (~6 min : un forward `port` de 40 couches)
Écrit `j5_port.safetensors` :
  - la branche uncond = les mêmes latents video / audio que `inputs.safetensors`, un autre texte (`text_u` [5,5120], graine 1), t = 731 : comme `forward_port` (J0)
    `x_in`, `rope`, `layer{i}_out` (i = 0..39), `velocity` [N_u, 64], plus `coords` [N_u, 9] et `modality` (int32), les entrées assemblées par `build_inputs` ;
  - un pas de sampler avec CFG, calculé avec le vrai `FlowUniPCMultistepScheduler` de SandAI (shift 7, 100 pas, démarré à la position de t = 731) à partir des vitesses
    cond (`forward_port.velocity`) et uncond ci-dessus, CFG 5,0 video / 7,0 audio comme `cfg_velocity` : `step_xv_next` [nv, 48], `step_xa_next` [na, 64] (disposition en tokens).
`strata-magi2 test-step` compare à ces tenseurs : couche par couche sur les deux branches, vitesses, puis le pas CFG + sampler à partir des vitesses du golden (1e-5) et
des vitesses des cartes (borne = tolérance de vitesse de J4).
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from safetensors.torch import load_file, save_file

import model as M
from ckpt import Checkpoint
from inputs_demo import T_INT, tiny_inputs
from sampler_golden import load_scheduler

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--sandai", default=os.path.join(HERE, "sandai", "inference", "pipeline", "sampler.py"))
    ap.add_argument("--uncond-tokens", type=int, default=5)
    a = ap.parse_args()
    (video, audio, text, t_int, _), inp = tiny_inputs()
    g = torch.Generator().manual_seed(1)
    text_u = torch.randn(a.uncond_tokens, 5120, generator=g)
    inp_u = M.build_inputs(video, audio, text_u, t_int)
    ck = Checkpoint()
    t0 = time.time()
    vel_u, taps = M.forward(ck, inp_u, M.Policy.preset("port"), log=lambda i: print(f"[uncond] couche {i} faite ({time.time() - t0:.0f}s)", flush=True))
    out = {k: v.detach().contiguous().clone() for k, v in {**taps, "velocity": vel_u}.items()}
    out["text_u"] = text_u.contiguous()
    out["coords"] = inp_u.coords.contiguous()
    out["modality"] = inp_u.modality.to(torch.int32).contiguous()

    # un pas complet : CFG puis scheduler de SandAI, depuis la position de t = 731 (premier pas : ordre 1, pas de correcteur)
    fwd = load_file(f"{a.goldens}/forward_port.safetensors")
    nv, na = inp.n_video, inp.n_audio
    vc, vu = fwd["velocity"], vel_u
    scale_v, scale_a = torch.tensor([5.0]), 7.0   # precalculate_cfg : tenseur [5.0] pour la video, flottant pour l'audio
    cfg_v = vu[:nv, :48] + scale_v * (vc[:nv, :48] - vu[:nv, :48])
    cfg_a = vu[nv:nv + na] + scale_a * (vc[nv:nv + na] - vu[nv:nv + na])
    Sched = load_scheduler(a.sandai)
    sv, sa = Sched(), Sched()
    sv.set_timesteps(100, shift=7.0)
    sa.set_timesteps(100, shift=7.0)
    t = sv.timesteps[sv.timesteps == T_INT]
    assert t.numel() == 1, f"t = {T_INT} n'est pas dans le calendrier : {sv.timesteps.tolist()}"
    xv, xa = inp.tokens[:nv, :48].unsqueeze(0).contiguous(), inp.tokens[nv:nv + na, :64].unsqueeze(0).contiguous()
    out["step_xv_next"] = sv.step(cfg_v.unsqueeze(0), t[0], xv, return_dict=False)[0][0].contiguous()
    out["step_xa_next"] = sa.step(cfg_a.unsqueeze(0), t[0], xa, return_dict=False)[0][0].contiguous()
    out["step_index"] = torch.tensor([int((sv.timesteps == T_INT).nonzero()[0])], dtype=torch.int64)
    print("pas : position", int(out["step_index"][0]), "; |x_next - x| video", float((out["step_xv_next"] - xv[0]).norm() / xv[0].norm()), "audio", float((out["step_xa_next"] - xa[0]).norm() / xa[0].norm()))
    save_file(out, f"{a.goldens}/j5_port.safetensors")
    print(f"écrit {a.goldens}/j5_port.safetensors ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
