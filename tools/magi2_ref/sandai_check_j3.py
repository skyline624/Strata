"""J3 : taps de l'attention (goldens j3_*.safetensors) contre le VRAI `layer.attention` de SandAI exécuté sur CPU,
à partir de la même entrée `attn_in`. Politique `sandai` (goldens j3_sandai / j3_long_sandai).
Usage : python sandai_check_j3.py [--goldens goldens] [--cases tiny,long] [--layers 0,2,39] [--long-layers 0,2]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import sandai_check as sc  # installe les stubs, charge le vrai magi2_preview.py
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

m, ref = sc.m, sc.ref


def sdpa_sink_groups(q, k, v, varlen_handler, cp_split_sizes, softcap, sinks, hg: int = 4):
    """Même calcul que sc.sdpa_sink, par groupes de `hg` têtes (le masque complet [1,24,N,N+1] fp32 ferait 1,5 Go à N=4000)."""
    q, k, v = (t.squeeze(0).bfloat16() for t in (q, k, v))
    outs = []
    for h0 in range(0, q.shape[1], hg):
        s = slice(h0, h0 + hg)
        outs.append(sc.sdpa_sink(q[None, :, s], k[None, :, s], v[None, :, s], varlen_handler, cp_split_sizes, softcap, sinks[:, s]))
    return torch.cat(outs, 1)


def run_attention(layer, attn_in, modality, rope):
    """attn_in [N,3072] bf16 (ordre d'origine) -> dict de taps SandAI remis dans l'ordre d'origine."""
    n = attn_in.shape[0]
    disp = m.ModalityDispatcher(modality.to(torch.int32), 3)
    cu = torch.tensor([0, n], dtype=torch.int32)
    vh = m.VarlenHandler(cu, cu, n, n)
    cap, handles = {}, []
    att = layer.attention
    inv = disp._inv_permute
    handles.append(att.pre_norm.register_forward_hook(lambda mod, a, o: cap.__setitem__("attn_h", inv(o))))
    handles.append(att.linear_g.register_forward_hook(lambda mod, a, o: cap.__setitem__("attn_g", inv(o).reshape(n, -1))))
    handles.append(att.linear_qkv.register_forward_hook(lambda mod, a, o: cap.__setitem__("attn_qkv", inv(o))))
    handles.append(att.linear_proj.register_forward_pre_hook(lambda mod, a: cap.__setitem__("attn_gated", inv(a[0]))))
    handles.append(att.linear_proj.register_forward_hook(lambda mod, a, o: cap.__setitem__("attn_out", inv(o))))

    def fa(q, k, v, *rest):
        out = sdpa_sink_groups(q, k, v, *rest)
        cap["attn_q_post"], cap["attn_k_post"] = q.squeeze(0).bfloat16(), k.squeeze(0).bfloat16()
        cap["attn_core"] = out.reshape(n, -1)
        return out

    m.flash_attn_with_sink = fa
    try:
        with torch.no_grad():
            att(disp._permute(attn_in), rope, vh, disp, torch.tensor([n]))
    finally:
        for h in handles:
            h.remove()
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--cases", default="tiny,long")
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--long-layers", default="0,2")
    ap.add_argument("--out", default="results/sandai_check_j3_results.json")
    a = ap.parse_args()
    cfg, ck = ref.Cfg(), sc.Checkpoint()
    results = {}
    for case, fname, layers in (("tiny", "j3_sandai", a.layers), ("long", "j3_long_sandai", a.long_layers)):
        if case not in a.cases.split(","):
            continue
        g = load_file(f"{a.goldens}/{fname}.safetensors")
        results[case] = {}
        for i in (int(v) for v in layers.split(",")):
            t0 = time.time()
            layer = sc.build_layer(ck, i, cfg)
            cap = run_attention(layer, g[f"layer{i}_attn_in"].bfloat16(), g["modality"], g["rope"])
            r = {}
            for k, theirs in cap.items():
                mine = g[f"layer{i}_{k}"]
                r[k] = sc.errs(mine, theirs.reshape(mine.shape))
            results[case][i] = r
            print(f"[{case}] couche {i} ({time.time() - t0:.0f}s)", flush=True)
            for k, e in r.items():
                print(f"   {k:12s} L2 rel {e['rel_l2']:.3e}  max_abs {e['max_abs']:.3e}  max_abs/max|ref| {e['max_abs_over_ref_max']:.3e}", flush=True)
            del layer
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
