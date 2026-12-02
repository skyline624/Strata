"""Goldens du jalon J3 (attention) : entrée du bloc attention et taps intermédiaires, par politique.

Usage (serveur, CPU) : python make_goldens_j3.py [--goldens goldens] [--layers 0,2,39] [--policies port,sandai]
                                                 [--long-layers 0,2] [--long-policies port] [--video 48,5,24,32] [--skip-tiny] [--skip-long]
 - cas tiny (J0, N=49) : rejoue le début de chaque couche depuis forward_<policy>.safetensors, vérifie attn_out contre
   le golden J0 ; écrit j3_<policy>.safetensors
 - cas long (video [48,5,24,32] + audio [77,64] + texte [53,5120] = N 3970, graine 0, t=731) : entrée = pre_adapter ->
   mHC attn ; écrit j3_long_<policy>.safetensors
Clés : layer{i}_attn_{in,h,g,qkv,q_post,k_post,core,gated,out} (bf16 si exact, sinon fp32), modality int32 [N],
coords fp32 [N,9], rope fp32 [N,96].
"""
from __future__ import annotations

import argparse
import time

import torch
from safetensors.torch import load_file, save_file

import model as M
from ckpt import Checkpoint
from inputs_demo import tiny_inputs

TAPS = {"attn_in": "attn_in", "attn_h": "attn_h", "attn_g": "attn_g", "attn_qkv": "attn_qkv", "attn_q_post": "attn_q_post",
        "attn_k_post": "attn_k_post", "attn_core": "attn_core_out", "attn_gated": "attn_gated", "attn_out": "attn_out"}


def attn_taps(x, lw, ctx, tm):
    """x [N,12288] (act) -> début de layer_forward jusqu'à attn_out, taps dans ctx.taps ; tm : dict de temps."""
    n, pol = x.shape[0], ctx.pol
    t = time.time()
    s = x.reshape(n, 4, ctx.cfg.hidden)
    h_pre, _, _ = M.mhc_logits(s, lw, "attn", ctx)
    attn_in = M.mhc_apply_pre(s, h_pre, lw, "attn", ctx)
    tm["mhc"] = time.time() - t
    t = time.time()
    out = M.attention_block(attn_in, lw, ctx)
    ctx.taps["attn_out"] = out.float()
    tm["attention"] = time.time() - t


def pack(taps, i, out):
    for k, src in TAPS.items():
        t = taps[src].contiguous()
        if t.dtype == torch.float32 and torch.equal(t.bfloat16().float(), t):
            t = t.bfloat16()
        else:
            print(f"  ATTENTION layer{i}_{k} : valeurs non bf16, stocké en fp32", flush=True)
        out[f"layer{i}_{k}"] = t.contiguous().clone()


def finish(out, inp, rope, path):
    out["modality"] = inp.modality.to(torch.int32).contiguous().clone()
    out["coords"] = inp.coords.float().contiguous().clone()
    out["rope"] = rope.float().contiguous().clone()
    save_file(out, path)
    print(f"écrit {path}", flush=True)


def long_inputs(video_shape):
    g = torch.Generator().manual_seed(0)
    video = torch.randn(*video_shape, generator=g)
    audio = torch.randn(77, 64, generator=g)
    text = torch.randn(53, 5120, generator=g)
    return M.build_inputs(video, audio, text, 731)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--policies", default="port,sandai")
    ap.add_argument("--long-layers", default="0,2")
    ap.add_argument("--long-policies", default="port")
    ap.add_argument("--video", default="48,5,24,32")
    ap.add_argument("--skip-tiny", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    a = ap.parse_args()
    ck, cfg = Checkpoint(), M.Cfg()
    if not a.skip_tiny:
        _, inp = tiny_inputs()
        for name in a.policies.split(","):
            pol = M.Policy.preset(name)
            fwd = load_file(f"{a.goldens}/forward_{name}.safetensors")
            out = {}
            for i in (int(v) for v in a.layers.split(",")):
                x = (fwd["x_in"] if i == 0 else fwd[f"layer{i - 1}_out"]).to(pol.act)
                ctx = M.Ctx(inp, fwd["rope"], cfg, pol)
                ctx.tap_on = True
                tm = {}
                attn_taps(x, M.LayerWeights(ck, i, cfg), ctx, tm)
                ref = fwd[f"layer{i}_attn_out"]
                err = float((ctx.taps["attn_out"] - ref).norm() / ref.norm())
                print(f"[tiny {name}] couche {i}: attn_out rejoué vs golden J0, L2 rel = {err:.3e} ; temps CPU {tm}", flush=True)
                pack(ctx.taps, i, out)
            finish(out, inp, fwd["rope"], f"{a.goldens}/j3_{name}.safetensors")
    if not a.skip_long:
        t0 = time.time()
        inp = long_inputs(tuple(int(v) for v in a.video.split(",")))
        print(f"[long] N = {inp.modality.shape[0]}", flush=True)
        x0, rope = M.pre_adapter(inp, ck, cfg)
        print(f"[long] pre_adapter {time.time() - t0:.1f}s", flush=True)
        for name in a.long_policies.split(","):
            pol = M.Policy.preset(name)
            x = x0.to(pol.act)
            out = {}
            for i in (int(v) for v in a.long_layers.split(",")):
                ctx = M.Ctx(inp, rope, cfg, pol)
                ctx.tap_on = True
                tm = {}
                attn_taps(x, M.LayerWeights(ck, i, cfg), ctx, tm)
                print(f"[long {name}] couche {i}: temps CPU {tm}", flush=True)
                pack(ctx.taps, i, out)
            finish(out, inp, rope, f"{a.goldens}/j3_long_{name}.safetensors")


if __name__ == "__main__":
    main()
