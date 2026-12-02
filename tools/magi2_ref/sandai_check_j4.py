"""Jalon J4 : le forward complet de model.py (politique `sandai`) contre le vrai `Transformer.forward` de SandAI, sur CPU.

Comme sandai_check.py (mêmes stubs et mêmes remplacements de noyaux CUDA/Triton : attention, MoE, mHC fp32), mais on exécute le
module `Transformer` entier : PreAdapter (embedders fp32, RoPE avec ses propres bandes), écrasement des 64 premiers canaux par
le temps, TransformerBlock (40 couches chaînées, tri par modalité), PostAdapter. Poids : ceux du checkpoint, déquantifiés puis
arrondis bf16 (comme sandai_check). Compare à goldens/forward_sandai.safetensors (model.py, même entrée) :
  - sortie de PreAdapter (fp32) et table RoPE de SandAI (bandes calculées par SandAI, pas celles du checkpoint),
  - flux à la sortie de chacune des 40 couches (chaînes indépendantes : l'écart croît, voir README) ,
  - vitesse finale (lignes video, audio),
  - PostAdapter de SandAI et celui de model.py sur la même entrée (golden layer39_out) : doit être égal.
Usage : python sandai_check_j4.py [--goldens goldens] [--out sandai_check_j4_results.json]   (~15-20 min, ~10 Go de RAM)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

import sandai_check as sc  # installe les stubs, charge magi2_preview.py de SandAI
import model as ref
from ckpt import Checkpoint, ExpertBank
from inputs_demo import tiny_inputs

m = sc.m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldens", default="goldens")
    ap.add_argument("--out", default=os.path.join(sc.HERE, "sandai_check_j4_results.json"))
    a = ap.parse_args()

    m.flash_attn_with_sink, m._mh_moe_fwd = sc.sdpa_sink, sc.csr_moe
    m._hyper_connect, m._apply_hpre = sc.hyper_connect_fp32, sc.apply_hpre_fp32

    cfg, ck = ref.Cfg(), Checkpoint()
    _, inp = tiny_inputs()
    n = inp.modality.shape[0]
    fwd = load_file(f"{a.goldens}/forward_sandai.safetensors")
    m.ulysses_scheduler = lambda: SimpleNamespace(dispatch=lambda x: x, undispatch=lambda x: x, cp_split_sizes=[n])

    mc = sc.model_config(cfg)
    mc.text_in_channels, mc.video_in_channels, mc.audio_in_channels = cfg.text_ch, cfg.video_ch, cfg.audio_ch
    with torch.device("meta"):
        tf = m.Transformer(mc)
    t0 = time.time()
    pa = {}
    for emb in ("video", "audio", "text"):
        for p in ("weight", "bias"):
            pa[f"{emb}_embedder.{p}"] = ck.tensor(f"pre_adapter.{emb}_embedder.{p}")
    tf.pre_adapter.rope = m.ElementWiseFourierEmbed(cfg.head_dim, in_pixels=False, learnable=False)  # bandes de SandAI, réelles
    print("bandes SandAI vs checkpoint :", float((tf.pre_adapter.rope.bands - ck.tensor("pre_adapter.rope.bands")).abs().max()), flush=True)
    tf.pre_adapter.load_state_dict(pa, strict=False, assign=True)
    post = {f"final_{k}_{n_}.weight": ck.tensor(f"post_adapter.final_{k}_{n_}.weight") for k in ("norm", "linear") for n_ in ("video", "audio")}
    tf.post_adapter.load_state_dict(post, strict=True, assign=True)

    outs: dict[int, torch.Tensor] = {}
    for i in range(cfg.num_layers):
        layer = sc.build_layer(ck, i, cfg)
        tf.block.layers[i] = layer
        layer.register_forward_pre_hook(lambda mod, args, i=i: sc.CUR.__setitem__("bank", ExpertBank(ck, f"block.layers.{i}.mlp.moe_mlp")) if i in cfg.moe_layers else None)
        layer.register_forward_hook(lambda mod, args, out, i=i: outs.__setitem__(i, args[3]._inv_permute(out).float()))
        print(f"couche {i} construite ({time.time() - t0:.0f}s)", flush=True)

    pre_out = {}
    tf.pre_adapter.register_forward_hook(lambda mod, args, out: pre_out.update(x=out[0], rope=out[1]))
    cu = torch.tensor([0, n], dtype=torch.int32)
    vh = m.VarlenHandler(cu, cu, n, n)
    t1 = time.time()
    with torch.no_grad():
        v = tf(inp.tokens, inp.coords, inp.modality.to(torch.int32), vh, time_token_sequence=inp.time_emb)
    print(f"Transformer.forward SandAI : {time.time() - t1:.0f}s", flush=True)

    x0, rope = ref.pre_adapter(inp, ck, cfg)
    res = {
        "pre_adapter_x_vs_model_py": sc.errs(pre_out["x"], x0),   # SandAI écrase ensuite ses 64 premières colonnes en place (même tenseur) : comme model.py, égalité attendue
        "rope_sandai_vs_golden": sc.errs(pre_out["rope"], fwd["rope"]),
        "layers_chain_sandai_vs_model_py": {str(i): sc.errs(outs[i], fwd[f"layer{i}_out"]) for i in range(cfg.num_layers)},
        "velocity_all": sc.errs(v, fwd["velocity"]),
        "velocity_video": sc.errs(v[: inp.n_video, :48], fwd["velocity"][: inp.n_video, :48]),
        "velocity_audio": sc.errs(v[inp.n_video : inp.n_video + inp.n_audio], fwd["velocity"][inp.n_video : inp.n_video + inp.n_audio]),
    }
    vi = (inp.modality == 0).nonzero().flatten()
    ai = (inp.modality == 1).nonzero().flatten()
    xl = fwd["layer39_out"].to(torch.bfloat16)
    with torch.no_grad():
        res["post_adapter_same_input_sandai_vs_model_py"] = sc.errs(tf.post_adapter(xl, vi, ai), ref.post_adapter(xl, inp, ck, cfg))
    for k, e in res["layers_chain_sandai_vs_model_py"].items():
        if int(k) % 5 == 0 or int(k) == 39:
            print(f"couche {k:>2}: chaîne SandAI vs model.py  L2 rel {e['rel_l2']:.2e}  max_abs/max|ref| {e['max_abs_over_ref_max']:.2e}", flush=True)
    for k in ("pre_adapter_x_vs_model_py", "rope_sandai_vs_golden", "velocity_all", "velocity_video", "velocity_audio", "post_adapter_same_input_sandai_vs_model_py"):
        print(f"{k}: {json.dumps(res[k])}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
