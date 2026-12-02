"""Validation de model.py contre le vrai module SandAI (inference/model/magi2_preview.py) exécuté sur CPU.

Ce que le module SandAI exécute réellement ici : TransformerLayer (mHC, normes, attention, MLP dense / MoE, experts
partagés, routeur) et toutes ses briques PyTorch. Ce qui est remplacé, car CUDA/Triton uniquement :
  - flash_attn_with_sink  -> SDPA PyTorch avec une clé « puits » (attn_mask = logit du puits, valeur nulle)
  - flash_mh_moe_fwd      -> boucle PyTorch sur le format CSR de SandAI (gather_ids / probs / expert_offsets), le noyau
                             Triton du dépôt n'étant pas fourni dans l'extrait cloné
  - _hyper_connect / _apply_hpre -> versions fp32 (sémantique des noyaux Triton : accumulation fp32, un seul arrondi)
Les poids viennent des safetensors int8, déquantifiés puis arrondis en bf16 (poids bf16 du module SandAI).
Le module magi2_preview.py est chargé tel quel, avec des stubs pour triton, flash-attn, magi_compiler, la config pydantic.

Usage : python sandai_check.py --layers 0,2,39 [--chain] [--unpatched-mhc]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from types import SimpleNamespace

os.environ["TORCH_COMPILE_DISABLE"] = "1"
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch._dynamo  # noqa: E402,F401  (avant les stubs triton : dynamo sonde triton à l'import)
import torch.library  # noqa: E402,F401

# torch.compile -> identité (pas d'inductor / triton sur CPU) ; les @torch.compile du fichier SandAI deviennent de simples fonctions
torch.compile = lambda f=None, **k: (f if f is not None else (lambda g: g))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sandai"))
sys.path.insert(0, HERE)


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = []
    sys.modules[name] = m
    return m


def install_stubs():
    class _Const:  # tl.constexpr(1.702) -> 1.702
        def __new__(cls, v=None):
            return v

    _stub("triton", jit=lambda f=None, **k: (f if f is not None else (lambda g: g)), cdiv=lambda a, b: -(-a // b),
          next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    _stub("triton.language", constexpr=_Const)
    sys.modules["triton"].language = sys.modules["triton.language"]
    _stub("flash_attn_interface", flash_attn_3_cuda=None)
    _stub("magi_attn_extensions")
    _stub("magi_attn_extensions.fa3_interface_with_sink", FA3VarlenFuncWithSink=None, fa3_func_with_sink=None,
          fa3_varlen_func_with_sink=None)
    _stub("magi_compiler", magi_compile=lambda *a, **k: (lambda c: c), magi_register_custom_op=lambda *a, **k: (lambda f: f))
    _stub("inference.common")
    _stub("inference.common.magi2_config", ModelConfig=object, MoEConfig=object)
    _stub("inference.infra.parallelism")
    _stub("inference.infra.parallelism.all_to_all_primitive", batch_scatter_head_gather_seqlen=None, scatter_seqlen_gather_head=None)
    _stub("inference.infra.parallelism.context_parallel", ulysses_scheduler=None)


install_stubs()
import inference.model.magi2_preview as m  # noqa: E402  (le vrai fichier SandAI)

from ckpt import Checkpoint, ExpertBank  # noqa: E402
from convrot import dequantize  # noqa: E402
import model as ref  # noqa: E402
from inputs_demo import tiny_inputs  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
# Remplacements des noyaux CUDA/Triton
# ----------------------------------------------------------------------------------------------------------------


def sdpa_sink(q, k, v, varlen_handler, cp_split_sizes, softcap, sinks):
    """flash_attn_with_sink : q,k,v [1,N,H,D] ; sinks [1,H]. bf16 en entrée, calcul fp32, sortie bf16 [N,H,D]."""
    q, k, v = (t.squeeze(0).bfloat16().float() for t in (q, k, v))
    n, h, d = q.shape
    qh, kh, vh = (t.transpose(0, 1)[None] for t in (q, k, v))  # [1,H,N,D]
    k_ext = torch.cat([kh, torch.zeros(1, h, 1, d)], 2)
    v_ext = torch.cat([vh, torch.zeros(1, h, 1, d)], 2)
    mask = torch.zeros(1, h, n, n + 1)
    mask[..., -1] = sinks.float().reshape(1, h, 1)  # le logit du puits s'ajoute tel quel (après le scale)
    out = F.scaled_dot_product_attention(qh, k_ext, v_ext, attn_mask=mask)  # scale = D^-0.5
    return out[0].transpose(0, 1).bfloat16()


CUR = {"bank": None}


def csr_moe(x, gather_ids, probs, expert_offsets, W_gate, W_up, W_down):
    """Sémantique de flash_mh_moe_fwd : par expert global g, y = (swiglu7(x W_gate[g], x W_up[g])) W_down[g] * prob.

    x [S,H,D] ; poids SandAI au format [E, in, out]. Ici déquantifiés expert par expert depuis la banque int8."""
    s, h, d = x.shape
    bank: ExpertBank = CUR["bank"]
    out = torch.zeros(s, h, d, dtype=torch.float32)
    offs = expert_offsets.tolist()
    for g in range(len(offs) - 1):
        a, b = offs[g], offs[g + 1]
        if a == b:
            continue
        tok, head = gather_ids[a:b].long(), g // 256
        wg = bank.expert("gate", g).dequantized().T.to(torch.bfloat16)  # [256 in, 1280 out]
        wu = bank.expert("up", g).dequantized().T.to(torch.bfloat16)
        wd = bank.expert("down", g).dequantized().T.to(torch.bfloat16)  # [1280 in, 256 out]
        xs = x[tok, head].bfloat16()
        gate, up = (xs @ wg).float().clamp(max=7.0), (xs @ wu).float().clamp(-7.0, 7.0)
        hid = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).bfloat16()
        out[tok, head] += (hid @ wd).float() * probs[a:b, None]
    return out.to(x.dtype)


def hyper_connect_fp32(res, out, h_post, h_res, backend):
    mix = torch.einsum("tij,tjc->tic", h_res.float(), res.float()) + torch.einsum("tn,tc->tnc", h_post.float(), out.float())
    return mix.to(res.dtype)


def apply_hpre_fp32(h_pre, x, backend):
    return torch.einsum("tn,tnc->tc", h_pre.float(), x.float()).to(x.dtype)


# ----------------------------------------------------------------------------------------------------------------
# Construction d'une couche SandAI avec les poids du checkpoint
# ----------------------------------------------------------------------------------------------------------------


def model_config(cfg: ref.Cfg):
    return SimpleNamespace(
        num_layers=cfg.num_layers, hidden_size=cfg.hidden, head_dim=cfg.head_dim, num_heads_q=cfg.heads, num_heads_kv=cfg.heads,
        params_dtype=torch.bfloat16, intermediate_factor=4, mm_layers=list(cfg.mm_layers), layer_activation_types={},
        activation_type="swiglu7", attn_softcap=-1.0, attn_gating=SimpleNamespace(enable=True),
        attn_sinks=SimpleNamespace(enable=True, sink_token_num=1),
        mhc_config=SimpleNamespace(enable=True, num_stream=4, alpha_init=0.01),
        moe_config=SimpleNamespace(
            num_experts=256, top_k=6, score_func="sigmoid", route_norm=True, route_scale=4.9, moe_layers=list(cfg.moe_layers),
            expert_intermediate_size=1280, shared_expert_intermediate_size=1280, modality_specific_expert_intermediate_size=1280,
            num_heads=12, split_merge_intermediate_size=None,
        ),
    )


def build_layer(ck: Checkpoint, i: int, cfg: ref.Cfg):
    mc = model_config(cfg)
    with torch.device("meta"):  # les 7 Go de W_gate/W_up/W_down ne sont jamais alloués
        layer = m.TransformerLayer(mc, i)
    P, mm, moe = f"block.layers.{i}.", i in cfg.mm_layers, i in cfg.moe_layers
    bf = lambda t: t.to(torch.bfloat16)
    deq = lambda n: ck.linear(P + n).dequantized().to(torch.bfloat16)
    cat = lambda names: torch.cat([deq(n) for n in names], 0)
    mods = lambda n: [f"{n}.{k}" for k in range(3)] if mm else [n]
    sd = {n: ck.tensor(P + n) for n in (
        "attention.pre_norm.weight", "attention.q_norm.weight", "attention.k_norm.weight", "attention.sinks", "mhc_norm.weight",
        "mhc_phi_fused_attn", "mhc_phi_fused_mlp", "mlp.pre_norm.weight",
        *[f"mhc_{k}_{p}_{b}" for k in ("alpha", "bias") for p in ("pre", "post", "res") for b in ("attn", "mlp")],
    )}
    if mm:
        sd["attention.linear_g.weight"] = torch.cat([ck.tensor(P + f"attention.linear_g.{k}.weight") for k in range(3)], 0)
    else:
        sd["attention.linear_g.weight"] = ck.tensor(P + "attention.linear_g.weight")
    sd["attention.linear_qkv.weight"] = cat(mods("attention.linear_qkv"))
    sd["attention.linear_proj.weight"] = cat(mods("attention.linear_proj"))
    if moe:
        sd["mlp.split_linear.weight"] = deq("mlp.split_linear")
        sd["mlp.merge_linear.weight"] = deq("mlp.merge_linear")
        sd["mlp.shared_expert_fc1.weight"] = deq("mlp.shared_expert_fc1")
        sd["mlp.shared_expert_fc2.weight"] = deq("mlp.shared_expert_fc2")
        sd["mlp.modality_specific_shared_expert_fc1.weight"] = cat([f"mlp.modality_specific_shared_expert_fc1.{k}" for k in range(3)])
        sd["mlp.modality_specific_shared_expert_fc2.weight"] = cat([f"mlp.modality_specific_shared_expert_fc2.{k}" for k in range(3)])
        sd["mlp.moe_mlp.gate"] = ck.tensor(P + "mlp.moe_mlp.router.weight")
        bias = ck.tensor(P + "mlp.moe_mlp.router.bias")
        sd["mlp.moe_mlp.router.expert_bias"] = bias
        sd["mlp.moe_mlp.router.expert_bias_ema"] = bias
    else:
        sd["mlp.up_gate_proj.weight"] = cat(mods("mlp.up_gate_proj"))
        sd["mlp.down_proj.weight"] = cat(mods("mlp.down_proj"))
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    # `missing` ne doit contenir que les trois banques d'experts (restées sur meta)
    assert all(k.endswith(("W_gate", "W_up", "W_down")) for k in missing), missing
    assert not unexpected, unexpected
    if moe:
        CUR["bank"] = ExpertBank(ck, P + "mlp.moe_mlp")
    return layer


def sandai_layer_forward(layer, x, inp: ref.Inputs, rope, probe: dict | None = None):
    """x : [N, 12288] bf16 dans l'ordre d'origine ; SandAI travaille en ordre trié par modalité.
    `probe` (dict) reçoit les sorties de l'attention, du MLP/MoE et du routeur (remises dans l'ordre d'origine)."""
    n = x.shape[0]
    disp = m.ModalityDispatcher(inp.modality.to(torch.int32), 3)
    cu = torch.tensor([0, n], dtype=torch.int32)
    vh = m.VarlenHandler(cu, cu, n, n)
    handles = []
    if probe is not None:
        handles.append(layer.attention.register_forward_hook(lambda mod, a, o: probe.__setitem__("attn_out", disp._inv_permute(o).float())))
        handles.append(layer.mlp.register_forward_hook(lambda mod, a, o: probe.__setitem__("mlp_out", disp._inv_permute(o).float())))
        if hasattr(layer.mlp, "moe_mlp"):
            moe = layer.mlp.moe_mlp
            orig = moe._route

            def route_probe(xh):
                p, i = orig(xh)
                probe["router_probs"], probe["router_idx"] = p[:, disp.inv_permute_mapping], i[:, disp.inv_permute_mapping]
                return p, i

            moe._route = route_probe
    try:
        with torch.no_grad():
            y = layer(disp._permute(x), rope, vh, disp, torch.tensor([n]))
            return disp._inv_permute(y)
    finally:
        for h in handles:
            h.remove()
        if probe is not None and hasattr(layer.mlp, "moe_mlp"):
            del layer.mlp.moe_mlp._route


def errs(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return {
        "max_abs": float(d.max()), "ref_max_abs": float(b.abs().max()), "max_abs_over_ref_max": float(d.max() / b.abs().max()),
        "rel_l2": float((a - b).norm() / b.norm()), "mean_abs": float(d.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--chain", action="store_true", help="les 40 couches enchaînées des deux côtés (indépendamment)")
    ap.add_argument("--unpatched-mhc", action="store_true", help="garder _hyper_connect/_apply_hpre bf16 de SandAI (chemin CPU)")
    ap.add_argument("--out", default=os.path.join(HERE, "sandai_check_results.json"))
    a = ap.parse_args()

    m.flash_attn_with_sink = sdpa_sink
    m._mh_moe_fwd = csr_moe
    if not a.unpatched_mhc:
        m._hyper_connect, m._apply_hpre = hyper_connect_fp32, apply_hpre_fp32

    cfg, ck = ref.Cfg(), Checkpoint()
    _, inp = tiny_inputs()
    pol = ref.Policy.preset("sandai")
    x0, rope = ref.pre_adapter(inp, ck, cfg)
    x0 = x0.to(torch.bfloat16)
    results = {"policy": "sandai (bf16, poids déquantifiés arrondis bf16)", "unpatched_mhc": a.unpatched_mhc, "per_layer": {}}
    want = [int(s) for s in a.layers.split(",")] if a.layers else []
    xm = xs = x0  # chaînes indépendantes (mine / SandAI) pour --chain ; xm sert aussi d'entrée commune par couche
    last = cfg.num_layers - 1 if a.chain else max(want)
    t0 = time.time()
    for i in range(last + 1):
        ctx = ref.Ctx(inp, rope, cfg, pol)
        ctx.tap_on = True
        x_in = xm
        mine = ref.layer_forward(xm, ref.LayerWeights(ck, i, cfg), ctx)
        if i in want or a.chain:
            layer = build_layer(ck, i, cfg)
            probe: dict = {}
            theirs_same = sandai_layer_forward(layer, x_in, inp, rope, probe)
            r = {"same_input": errs(mine, theirs_same),
                 "attn_out": errs(ctx.taps["attn_out"], probe["attn_out"]), "mlp_out": errs(ctx.taps["mlp_out"], probe["mlp_out"])}
            if "router_idx" in probe:
                mi, ti = ctx.taps["router_idx"].sort(-1).values, probe["router_idx"].sort(-1).values
                r["router"] = {"idx_set_equal_fraction": float((mi == ti).all(-1).float().mean()),
                               "probs_max_abs": float((ctx.taps["router_probs"].gather(-1, ctx.taps["router_idx"].argsort(-1))
                                                       - probe["router_probs"].gather(-1, probe["router_idx"].argsort(-1))).abs().max())}
            if a.chain:
                xs = sandai_layer_forward(layer, xs, inp, rope)
                r["chain_mine_vs_sandai"] = errs(mine, xs)
            results["per_layer"][i] = r
            print(f"couche {i:2d} ({time.time() - t0:.0f}s) mêmes entrées : {json.dumps({k: v for k, v in r.items() if k != 'chain_mine_vs_sandai'})}", flush=True)
            if a.chain:
                print(f"           chaînes indépendantes : {r['chain_mine_vs_sandai']}", flush=True)
            del layer
        xm = mine
    json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
