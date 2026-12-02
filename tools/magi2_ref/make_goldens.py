"""Génère les tenseurs de référence (goldens) du cas minuscule et des opérations unitaires.

Usage (sur le serveur, CPU) : python make_goldens.py [--out goldens] [--policies exact,port,sandai] [--ops-only]
Sortie : ops.safetensors, inputs.safetensors, inputs_refimage.safetensors, forward_<policy>.safetensors, report.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from safetensors.torch import save_file

import model as M
from ckpt import Checkpoint
from convrot import ConvRotLinear, dequantize, hadamard, quantize_rowwise, rotate_blocks
from inputs_demo import T_INT, tiny_inputs

TAP_LAYERS = (0, 2, 39)  # denses 0 et 39, MoE 2 : détails (attention, routeur, MoE) en plus des sorties de couche


def c(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().clone()


def save_inputs(out: str):
    (video, audio, text, t_int, _), inp = tiny_inputs()
    d = {
        "video_latent": video, "audio_latent": audio, "text_emb": text, "t_int": torch.tensor([t_int], dtype=torch.int64),
        "tokens": inp.tokens, "modality": inp.modality.to(torch.int32), "coords": inp.coords, "time_emb": inp.time_emb,
    }
    save_file({k: c(v) for k, v in d.items()}, f"{out}/inputs.safetensors")
    # variante avec une image de référence : seulement l'assemblage (coords / modalités / temps), pas de forward
    (v2, a2, t2, ti, refs), inp2 = tiny_inputs(with_ref_image=True)
    d2 = {"video_latent": v2, "audio_latent": a2, "text_emb": t2, "ref_feat": refs[0][0], "ref_special": refs[0][1],
          "tokens": inp2.tokens, "modality": inp2.modality.to(torch.int32), "coords": inp2.coords, "time_emb": inp2.time_emb}
    save_file({k: c(x) for k, x in d2.items()}, f"{out}/inputs_refimage.safetensors")
    return inp


def op_goldens(ck: Checkpoint, out: str):
    g = torch.Generator().manual_seed(1234)
    r = lambda *s: torch.randn(*s, generator=g)
    d: dict[str, torch.Tensor] = {}
    # --- Hadamard
    for n in (4, 16, 64, 256):
        d[f"hadamard.H{n}"] = hadamard(n).contiguous()
    # --- linéaire ConvRot dense réel (layer 2 attention.linear_proj : [3072,3072], g=256), x en bf16 comme dans le port
    lin = ck.linear("block.layers.2.attention.linear_proj")
    x = r(5, 3072).bfloat16()
    xr = rotate_blocks(x, lin.g)  # rotation dans le dtype de x (bf16)
    xq, sx = quantize_rowwise(xr)
    d["convrot_dense.q"], d["convrot_dense.scale"] = lin.q.contiguous(), lin.scale.contiguous()
    d["convrot_dense.x_bf16"] = x.contiguous()
    d["convrot_dense.x_rot_bf16"] = xr.contiguous()
    d["convrot_dense.x_q"], d["convrot_dense.x_scale"] = xq, sx
    d["convrot_dense.acc_int32"] = (xq.double() @ lin.q.T.double()).round().to(torch.int32)
    d["convrot_dense.y_exact"] = lin(x, "exact")
    d["convrot_dense.y_w8a8"] = lin(x, "w8a8")
    d["convrot_dense.y_w8a16"] = lin(x, "w8a16")
    d["convrot_dense.y_bf16"] = lin(x, "bf16", torch.bfloat16).float()
    d["convrot_dense.w_dequant_row0_3"] = lin.dequantized()[:3].contiguous()
    # --- experts réels (layer 2, tête 3, expert 17) : gate [1280,256] g=256 ; down [256,1280] g=256 (5 blocs)
    bank = M.LayerWeights(ck, 2, M.Cfg()).experts()
    gid = 3 * 256 + 17
    ge, dn = bank.expert("gate", gid), bank.expert("down", gid)
    xe, xd = r(6, 256), r(6, 1280)
    d["expert_gate.q"], d["expert_gate.scale"], d["expert_gate.x"] = ge.q.contiguous(), ge.scale.contiguous(), xe
    d["expert_gate.y_exact"], d["expert_gate.y_w8a16"], d["expert_gate.y_w8a8"] = ge(xe, "exact"), ge(xe, "w8a16"), ge(xe, "w8a8")
    d["expert_down.q"], d["expert_down.scale"], d["expert_down.x"] = dn.q.contiguous(), dn.scale.contiguous(), xd
    d["expert_down.y_exact"], d["expert_down.y_w8a16"], d["expert_down.y_w8a8"] = dn(xd, "exact"), dn(xd, "w8a16"), dn(xd, "w8a8")
    d["expert_id"] = torch.tensor([gid], dtype=torch.int64)
    # --- RoPE : table d'un petit cas (inputs.safetensors a celle du cas minuscule) ; ici grille 3x5x7 + application split-half
    bands = ck.tensor("pre_adapter.rope.bands")
    coords = M.get_coords((3, 5, 7), (3, 5, 7))
    d["rope.bands"], d["rope.coords_video_3x5x7"], d["rope.table_video_3x5x7"] = bands, coords, M.rope_table(coords, bands)
    q = r(coords.shape[0], 24, 128)
    d["rope.q_in"], d["rope.q_out"] = q, M.rotate_half_rope(q, d["rope.table_video_3x5x7"], 96)
    # --- RMSNorm multi-modalité (poids +1), swiglu7, Sinkhorn
    xn, wn = r(10, 3072), r(3072) * 0.1
    d["rmsnorm.x"], d["rmsnorm.w"], d["rmsnorm.y"] = xn, wn, M.rms_norm(xn, wn, 1e-6, torch.float32)
    xs = r(10, 64) * 4
    d["swiglu7.x"], d["swiglu7.y"] = xs, M.swiglu7(xs, torch.float32)
    hs = r(10, 4, 4)
    d["sinkhorn.in"], d["sinkhorn.out"] = hs, M.sinkhorn(hs, 20, 1e-12)
    # --- attention bidirectionnelle avec puits : q,k,v [40,24,128], sinks [24]
    q2, k2, v2, sk = r(40, 24, 128), r(40, 24, 128), r(40, 24, 128), r(24)
    d["attn.q"], d["attn.k"], d["attn.v"], d["attn.sinks"] = q2, k2, v2, sk
    d["attn.out"] = M.attention_with_sink(q2, k2, v2, sk)
    d["attn.out_no_sink_reference"] = M.attention_with_sink(q2, k2, v2, torch.full((24,), -1e9))  # = softmax pur
    save_file({k: c(v) for k, v in d.items()}, f"{out}/ops.safetensors")
    return {k: (list(v.shape), str(v.dtype)) for k, v in d.items()}


def run_policy(ck, inp, name, out, ref_run=None):
    pol = M.Policy.preset(name)
    t0 = time.time()
    v, taps = M.forward(ck, inp, pol, tap_layers=TAP_LAYERS, log=lambda i: print(f"[{name}] couche {i} fait ({time.time() - t0:.0f}s)", flush=True))
    save_file({k: c(t) for k, t in {**taps, "velocity": v}.items()}, f"{out}/forward_{name}.safetensors")
    rep = {"seconds": round(time.time() - t0)}
    if ref_run is not None:
        rv, rt = ref_run
        err = lambda a, b: float((a - b).norm() / b.norm())
        n_v, n_a = inp.n_video, inp.n_audio
        rep["velocity_rel_l2_vs_exact"] = err(v, rv)
        rep["velocity_video_rel_l2"] = err(v[:n_v, :48], rv[:n_v, :48])
        rep["velocity_audio_rel_l2"] = err(v[n_v : n_v + n_a], rv[n_v : n_v + n_a])
        rep["layer_out_rel_l2_vs_exact"] = {str(i): err(taps[f"layer{i}_out"], rt[f"layer{i}_out"]) for i in range(40)}
        for k in ("layer2_router_idx",):
            a, b = taps[k].sort(-1).values, rt[k].sort(-1).values
            rep["layer2_router_idx_set_equal_fraction"] = float((a == b).all(-1).float().mean())
    return (v, taps), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="goldens")
    ap.add_argument("--policies", default="exact,port,sandai")
    ap.add_argument("--ops-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ck = Checkpoint()
    inp = save_inputs(a.out)
    report = {"ops": op_goldens(ck, a.out)}
    print("ops ok", flush=True)
    if not a.ops_only:
        ref_run = None
        for name in a.policies.split(","):
            res, rep = run_policy(ck, inp, name, a.out, ref_run)
            if name == "exact":
                ref_run = res
            report[name] = rep
            json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)
    json.dump(report, open(f"{a.out}/report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
