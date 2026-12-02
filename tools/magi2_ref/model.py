"""Référence PyTorch lisible du forward MAGI-2 preview (transformer 114B MoE), couche par couche.

Suit inference/model/magi2_preview.py de SandAI-org/MAGI-2-preview (cité `R:<ligne>` là où la maths n'est pas
évidente). Les poids viennent directement des safetensors int8 ConvRot, une couche à la fois ; pour les couches MoE,
seuls les experts réellement choisis sont lus et déquantifiés. Tout tourne sur CPU, une séquence à la fois.

Ordre des tokens (comme preview_data_proxy.py) : [video T*H*W | audio | texte | (spécial_k, patches_k)*].
Aucune permutation par modalité ici (SandAI trie les tokens par modalité pour ses GEMM groupés puis remet
l'ordre pour l'attention) : on applique les poids de chaque modalité par masque, mathématiquement identique.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from ckpt import Checkpoint, ExpertBank
from convrot import ConvRotLinear

VIDEO, AUDIO, TEXT = 0, 1, 2


@dataclass
class Cfg:  # configs/magi2_preview.json
    num_layers: int = 40
    hidden: int = 3072
    heads: int = 24
    head_dim: int = 128
    n_stream: int = 4
    video_ch: int = 48
    audio_ch: int = 64
    text_ch: int = 5120
    time_dim: int = 64
    mm_layers: tuple = (0, 1, 38, 39)
    moe_layers: tuple = tuple(range(2, 38))
    moe_heads: int = 12
    n_experts: int = 256
    top_k: int = 6
    route_scale: float = 4.9
    sk_iters: int = 20
    sk_eps: float = 1e-12
    eps: float = 1e-6
    rot_dim: int = 96  # RoPE : 96 premiers canaux de 128, split-half (3 axes x 16 bandes x 2 moities)


@dataclass
class Policy:
    """Précision numérique. `act` = dtype du flux résiduel et des sorties de chaque op.

    sandai : flux bf16, tout bf16 comme le module SandAI (poids déquantifiés puis arrondis en bf16).
    port   : flux bf16, denses en W8A8 (int8_linear), experts en W8A16, comme le port ComfyUI.
    exact  : tout en fp32, poids déquantifiés exacts (mode a). Référence « propre ».
    """

    act: torch.dtype = torch.bfloat16
    dense: str = "exact"
    expert: str = "exact"
    round_mhc: bool = True  # h_pre/h_post/h_res arrondis en `act` avant usage (R:3057-3099, out_dtype=s.dtype)

    @staticmethod
    def preset(name: str) -> "Policy":
        if name == "sandai":
            return Policy(torch.bfloat16, "bf16", "bf16", True)
        if name == "port":
            return Policy(torch.bfloat16, "w8a8", "w8a16", True)
        if name == "exact":
            return Policy(torch.float32, "exact", "exact", False)
        raise ValueError(name)


# ----------------------------------------------------------------------------------------------------------------
# Entrées : tokens, modalités, coordonnées RoPE, embedding temporel
# ----------------------------------------------------------------------------------------------------------------


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:  # R:2075
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def get_coords(shape, ref, offset=(0, 0, 0), time_positions=None) -> torch.Tensor:  # R:786
    """[T*H*W, 9] : (t, h, w, T, H, W, ref_T, ref_H, ref_W), fp32."""
    t = torch.arange(shape[0], dtype=torch.float32) + offset[0]
    h = torch.arange(shape[1], dtype=torch.float32) + offset[1]
    w = torch.arange(shape[2], dtype=torch.float32) + offset[2]
    grid = torch.stack(torch.meshgrid(t, h, w, indexing="ij"), -1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref], dtype=torch.float32).expand(grid.shape[0], -1)
    return torch.cat([grid, meta], -1)


def rope_table(coords: torch.Tensor, bands: torch.Tensor) -> torch.Tensor:  # R:738 ElementWiseFourierEmbed.forward
    """[N, 96] = [sin(3 axes x 16 bandes) | cos(...)] ; bands = pre_adapter.rope.bands [16] fp32."""
    xyz, sizes, refs = coords[:, :3], coords[:, 3:6], coords[:, 6:9]
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    assert not scales.isnan().any() and not scales.isinf().any()
    centers = (sizes - 1) / 2
    centers[:, 0] = 0  # l'axe temps n'est pas centré
    proj = (xyz - centers).unsqueeze(-1) * scales.unsqueeze(-1) * bands
    return torch.cat((proj.sin(), proj.cos()), dim=1).flatten(1)


@dataclass
class Inputs:
    tokens: torch.Tensor  # [N, 5120] fp32, canaux zéro-paddés (comme _pad_cat)
    modality: torch.Tensor  # [N] int64 : 0 video, 1 audio, 2 texte (spécial d'image = texte, ses patches = video)
    coords: torch.Tensor  # [N, 9] fp32
    time_emb: torch.Tensor  # [N, 64] fp32 : écrase les 64 premiers canaux de l'embedding
    n_video: int = 0
    n_audio: int = 0
    n_text: int = 0


def build_inputs(video, audio, text, t_int, ref_images=(), cfg: Cfg = Cfg()) -> Inputs:
    """video [48,T,H,W] ; audio [La,64] ; text [Lt,5120] ; t_int : timestep entier (0..999) ;
    ref_images : liste de (feat [48,1,h,w], special [5120]). Patch 1x1x1, spatial_rope_interpolation='extra'."""
    _, T, H, W = video.shape
    vt = video.permute(1, 2, 3, 0).reshape(-1, cfg.video_ch)  # ordre (T,H,W), comme UnfoldNd
    La, Lt = audio.shape[0], text.shape[0]
    feats = [vt, audio, text]
    mods = [VIDEO] * vt.shape[0] + [AUDIO] * La + [TEXT] * Lt
    coords = [
        get_coords((T, H, W), (T, H, W)),
        get_coords((La, 1, 1), ((La - 1) // 8 + 1, 1, 1)),
        get_coords((Lt, 1, 1), (1, 1, 1), offset=(-Lt, 0, 0)),
    ]
    # temps normalisé comme le sampler : t_batch/1000 en fp32 ; 0 pour texte et images de référence
    tn = torch.tensor(float(t_int), dtype=torch.float32) / 1000.0
    raw_t = [tn.expand(vt.shape[0]), tn.expand(La), torch.zeros(Lt)]
    for k, (feat, special) in enumerate(ref_images):
        h_i, w_i = feat.shape[-2:]
        toks = feat.permute(1, 2, 3, 0).reshape(-1, cfg.video_ch)
        t_off = T + 2 + k  # R:preview_data_proxy.py coords_to_cat
        feats += [special.reshape(1, -1), toks]
        mods += [TEXT] + [VIDEO] * toks.shape[0]
        coords.append(torch.tensor([[t_off, -1, -1, 1, h_i, w_i, 1, h_i, w_i]], dtype=torch.float32))
        coords.append(get_coords((1, h_i, w_i), (1, h_i, w_i), offset=(t_off, 0, 0)))
        raw_t += [torch.zeros(1), torch.zeros(toks.shape[0])]
    width = max(f.shape[-1] for f in feats)
    tokens = torch.cat([F.pad(f.float(), (0, width - f.shape[-1])) for f in feats], 0)
    return Inputs(
        tokens, torch.tensor(mods), torch.cat(coords, 0), sinusoidal_embedding_1d(cfg.time_dim, torch.cat(raw_t)),
        vt.shape[0], La, Lt,
    )


# ----------------------------------------------------------------------------------------------------------------
# Briques
# ----------------------------------------------------------------------------------------------------------------


def swiglu7(x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:  # R:87 ; colonnes paires = gate, impaires = linéaire
    x = x.float()
    return swiglu7_pair(x[..., ::2], x[..., 1::2], out_dtype)


def swiglu7_pair(gate: torch.Tensor, lin: torch.Tensor, out_dtype: torch.dtype, alpha=1.702, limit=7.0) -> torch.Tensor:
    gate, lin = gate.float().clamp(max=limit), lin.float().clamp(-limit, limit)
    return (gate * torch.sigmoid(alpha * gate) * (lin + 1.0)).to(out_dtype)  # +1 : biais du GPT-OSS


def rms_norm(x, w, eps, out_dtype, mod=None, nmod=1):  # R:497 MultiModalityRMSNorm : y = x*rsqrt(mean x^2+eps)*(w+1)
    """x [N, ..., D] ; w [nmod*D] fp32 (une tranche de D par modalité, indexée par `mod` [N])."""
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    d = x.shape[-1]
    if nmod == 1:
        return (t * (w.view(d) + 1)).to(out_dtype)
    wt = w.view(nmod, d)[mod]  # [N, D]
    wt = wt.view(x.shape[0], *([1] * (x.dim() - 2)), d)
    return (t * (wt + 1)).to(out_dtype)


def rotate_half_rope(x: torch.Tensor, rope: torch.Tensor, rot_dim: int) -> torch.Tensor:  # R:1138 apply_rotary_emb_torch
    """x [N, H, 128] fp32 ; rope [N, 96] = [sin 48 | cos 48]. Split-half sur les 96 premiers canaux, le reste inchangé."""
    half = rot_dim // 2
    sin, cos = rope[:, :half], rope[:, half:]
    cos2 = torch.cat([cos, cos], -1)[:, None, :]
    sin2 = torch.cat([sin, sin], -1)[:, None, :]
    xr = x[..., :rot_dim]
    rot = torch.cat([-xr[..., half:], xr[..., :half]], -1)
    return torch.cat([xr * cos2 + rot * sin2, x[..., rot_dim:]], -1)


def attention_with_sink(q, k, v, sinks, chunk: int = 1024) -> torch.Tensor:
    """Bidirectionnelle complète + une clé « puits » par tête (logit appris, valeur nulle).

    q,k,v [N, H, D] ; sinks [H]. out = softmax([q.k*D^-0.5, sink]) @ [v, 0]. Le logit du puits n'est PAS mis à
    l'échelle (le port ComfyUI l'ajoute après division par scale). Équivalent à out_flash * exp(lse)/(exp(lse)+exp(sink)).
    """
    n, h, d = q.shape
    scale = d**-0.5
    qf, kf, vf = q.float().transpose(0, 1), k.float().transpose(0, 1), v.float().transpose(0, 1)  # [H,N,D]
    out = torch.empty(h, n, d, dtype=torch.float32)
    sink = sinks.float().view(h, 1, 1)
    for s in range(0, n, chunk):
        logits = qf[:, s : s + chunk] @ kf.transpose(1, 2) * scale  # [H,c,N]
        m = torch.maximum(logits.amax(-1, keepdim=True), sink)
        p = torch.exp(logits - m)
        denom = p.sum(-1, keepdim=True) + torch.exp(sink - m)
        out[:, s : s + chunk] = (p @ vf) / denom
    return out.transpose(0, 1)  # [N,H,D]


def sinkhorn(h: torch.Tensor, iters: int, eps: float) -> torch.Tensor:  # R:1715 ; normalise colonnes puis lignes
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    return m


# ----------------------------------------------------------------------------------------------------------------
# Poids d'une couche (chargés à la demande, libérés avec l'objet)
# ----------------------------------------------------------------------------------------------------------------


class LayerWeights:
    def __init__(self, ck: Checkpoint, i: int, cfg: Cfg):
        self.ck, self.i, self.cfg = ck, i, cfg
        self.p = f"block.layers.{i}."
        self.mm = i in cfg.mm_layers
        self.moe = i in cfg.moe_layers
        self._c: dict[str, object] = {}

    def t(self, name: str) -> torch.Tensor:
        if name not in self._c:
            self._c[name] = self.ck.tensor(self.p + name)
        return self._c[name]

    def cr(self, name: str) -> ConvRotLinear:
        if name not in self._c:
            self._c[name] = self.ck.linear(self.p + name)
        return self._c[name]

    def per_modality(self, name: str, suffix: str = "") -> list:
        """Linéaires int8 d'une couche multimodale (`name.0/.1/.2`) ou unique (`name`)."""
        return [self.cr(f"{name}.{m}{suffix}") for m in range(3)] if self.mm else [self.cr(name + suffix)]

    def experts(self) -> ExpertBank:
        return ExpertBank(self.ck, self.p + "mlp.moe_mlp")


# ----------------------------------------------------------------------------------------------------------------
# Une couche
# ----------------------------------------------------------------------------------------------------------------


class Ctx:
    def __init__(self, inp: Inputs, rope: torch.Tensor, cfg: Cfg, pol: Policy):
        self.mod, self.rope, self.cfg, self.pol = inp.modality, rope, cfg, pol
        self.n = inp.modality.shape[0]
        self.groups = [(m, (inp.modality == m).nonzero().flatten()) for m in range(3)]
        self.groups = [(m, ix) for m, ix in self.groups if ix.numel()]
        self.taps: dict[str, torch.Tensor] = {}
        self.tap_on = False


def apply_linear(x, lins: list[ConvRotLinear], ctx: Ctx, mode: str) -> torch.Tensor:
    """Linéaire int8 unique (appliqué à tous les tokens) ou un par modalité."""
    a = ctx.pol.act
    x = x.to(a)
    if len(lins) == 1:
        return lins[0](x, mode, a)
    out = torch.zeros(x.shape[0], lins[0].out_features, dtype=a)
    for m, ix in ctx.groups:
        out[ix] = lins[m](x[ix], mode, a)
    return out


def plain_linear(x, ws: list[torch.Tensor], ctx: Ctx) -> torch.Tensor:
    """linear_g : poids bf16 non quantifiés, un par modalité (couches mm) ou unique."""
    a = ctx.pol.act
    if len(ws) == 1:
        return F.linear(x.to(a), ws[0].to(a))
    out = torch.zeros(x.shape[0], ws[0].shape[0], dtype=a)
    for m, ix in ctx.groups:
        out[ix] = F.linear(x[ix].to(a), ws[m].to(a))
    return out


def mhc_logits(s, lw: LayerWeights, branch: str, ctx: Ctx):
    """R:1966 apply_norm_and_compute_h_ : RMSNorm fp32 sur les 12288 canaux (poids mhc_norm partagé attn/mlp), puis phi."""
    n = s.shape[0]
    nm = 3 if lw.mm else 1
    normed = rms_norm(s.reshape(n, -1), lw.t("mhc_norm.weight"), ctx.cfg.eps, torch.float32, ctx.mod, nm)
    h = normed @ lw.t(f"mhc_phi_fused_{branch}")  # fp32 [N, 24]
    return h[:, :4], h[:, 4:8], h[:, 8:].reshape(-1, 4, 4)


def mhc_pre_coef(h_pre_, lw, branch, ctx):  # R:1979 : sigmoid(alpha*h_pre*scale+bias), arrondi au dtype du flux
    scale = 1.0 / math.sqrt(4 * ctx.cfg.hidden)
    pre = torch.sigmoid(lw.t(f"mhc_alpha_pre_{branch}") * scale * h_pre_ + lw.t(f"mhc_bias_pre_{branch}").unsqueeze(0))
    return pre.to(ctx.pol.act) if ctx.pol.round_mhc else pre


def mhc_apply_pre(s, h_pre_, lw, branch, ctx):  # u = sum_j pre_j * x_j
    pre = mhc_pre_coef(h_pre_, lw, branch, ctx)
    return torch.einsum("tn,tnc->tc", pre.float(), s.float()).to(ctx.pol.act)  # accumulation fp32, un seul arrondi


def mhc_connect(s, branch_out, h_post_, h_res_, lw, branch, ctx):
    """R:1999,1928 : x_i <- sum_j res_ij x_j + post_i * branche(u). post = 2*sigmoid(..), res = Sinkhorn(..)."""
    scale = 1.0 / math.sqrt(4 * ctx.cfg.hidden)
    post = 2.0 * torch.sigmoid(lw.t(f"mhc_alpha_post_{branch}") * scale * h_post_ + lw.t(f"mhc_bias_post_{branch}").unsqueeze(0))
    res = sinkhorn(
        lw.t(f"mhc_alpha_res_{branch}") * scale * h_res_.float() + lw.t(f"mhc_bias_res_{branch}").unsqueeze(0).float(),
        ctx.cfg.sk_iters,
        ctx.cfg.sk_eps,
    )
    if ctx.pol.round_mhc:
        post, res = post.to(ctx.pol.act), res.to(ctx.pol.act)
    out = torch.einsum("tij,tjc->tic", res.float(), s.float()) + torch.einsum("tn,tc->tnc", post.float(), branch_out.float())
    return out.to(ctx.pol.act), post, res


def attention_block(x, lw: LayerWeights, ctx: Ctx):
    """x = entrée de branche [N,3072] (act). R:2382 Attention.forward. Renvoie [N,3072] (act)."""
    cfg, a = ctx.cfg, ctx.pol.act
    nm = 3 if lw.mm else 1
    n = x.shape[0]
    h = rms_norm(x, lw.t("attention.pre_norm.weight"), cfg.eps, x.dtype, ctx.mod, nm)
    if ctx.tap_on:  # taps du jalon J3
        ctx.taps["attn_in"], ctx.taps["attn_h"] = x.float(), h.float()
    gws = [lw.t(f"attention.linear_g.{m}.weight") for m in range(3)] if lw.mm else [lw.t("attention.linear_g.weight")]
    g = plain_linear(h, gws, ctx).view(n, cfg.heads, 1)
    qkv = apply_linear(h, lw.per_modality("attention.linear_qkv"), ctx, ctx.pol.dense)
    if ctx.tap_on:
        ctx.taps["attn_g"], ctx.taps["attn_qkv"] = g.reshape(n, -1).float(), qkv.float()
    q, k, v = qkv.split([cfg.heads * cfg.head_dim] * 3, dim=1)
    q, k, v = (t.reshape(n, cfg.heads, cfg.head_dim) for t in (q, k, v))
    q = rms_norm(q, lw.t("attention.q_norm.weight"), cfg.eps, torch.float32, ctx.mod, nm)  # fp32, avant RoPE
    k = rms_norm(k, lw.t("attention.k_norm.weight"), cfg.eps, torch.float32, ctx.mod, nm)
    q, k = rotate_half_rope(q, ctx.rope, cfg.rot_dim), rotate_half_rope(k, ctx.rope, cfg.rot_dim)
    # R:2173 : q,k,v passent en bf16 dans flash_attn_with_sink (pas d'arrondi si la politique est fp32)
    q, k, v = q.to(a), k.to(a), v.to(a)
    if ctx.tap_on:
        ctx.taps["attn_q_post"], ctx.taps["attn_k_post"] = q.float(), k.float()
    out = attention_with_sink(q, k, v, lw.t("attention.sinks")[0]).to(a)
    if ctx.tap_on:
        ctx.taps["attn_core_out"] = out.float().reshape(n, -1)
    out = out * torch.sigmoid(g)  # porte sigmoïde par tête
    out = out.reshape(n, -1).to(a)
    if ctx.tap_on:
        ctx.taps["attn_gated"] = out.float()
    return apply_linear(out, lw.per_modality("attention.linear_proj"), ctx, ctx.pol.dense)


def dense_mlp(x, lw: LayerWeights, ctx: Ctx):  # R:2467 MLP
    nm = 3 if lw.mm else 1
    h = rms_norm(x, lw.t("mlp.pre_norm.weight"), ctx.cfg.eps, x.dtype, ctx.mod, nm)
    if ctx.tap_on:
        ctx.taps["mlp_h"] = h.float()  # entrée du MLP après pre_norm (jalon J2)
    h = apply_linear(h, lw.per_modality("mlp.up_gate_proj"), ctx, ctx.pol.dense)
    if ctx.tap_on:
        ctx.taps["mlp_up"] = h.float()
    h = swiglu7(h, ctx.pol.act)
    if ctx.tap_on:
        ctx.taps["mlp_act"] = h.float()
    return apply_linear(h, lw.per_modality("mlp.down_proj"), ctx, ctx.pol.dense)


def route(xh, lw: LayerWeights, cfg: Cfg):
    """R:2588 _route + route.py : sigmoid fp32 ; sélection sur scores + bias ; poids = scores gardés, L1, x4.9.

    xh [N,12,256] -> probs [12,N,6] fp32, idx [12,N,6]. `router.bias` = expert_bias_ema (voir README).
    """
    gate = lw.t("mlp.moe_mlp.router.weight").view(cfg.moe_heads, cfg.n_experts, 256).float()
    bias = lw.t("mlp.moe_mlp.router.bias").view(cfg.moe_heads, 1, cfg.n_experts).float()
    logits = torch.einsum("shd,hed->hse", xh.float(), gate)
    scores = torch.sigmoid(logits)
    idx = torch.topk(scores + bias, cfg.top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, idx), p=1, dim=-1, eps=1e-12) * cfg.route_scale
    return probs, idx, scores


def routed_experts(xh, probs, idx, bank: ExpertBank, ctx: Ctx):
    """Experts routés : y_tok,h = sum_k prob_k * W_down(swiglu7(x W_gate, x W_up)), seuls les experts choisis sont lus.

    Gate/up : [1280, 256] (in=256). Down : [256, 1280] (in=1280, 5 blocs de 256 pour la rotation).
    """
    cfg, a, mode = ctx.cfg, ctx.pol.act, ctx.pol.expert
    n = xh.shape[0]
    out = torch.zeros(n, cfg.moe_heads, 256, dtype=torch.float32)
    for hd in range(cfg.moe_heads):
        e_all = idx[hd]  # [N,6]
        for e in e_all.unique().tolist():
            tok, slot = (e_all == e).nonzero(as_tuple=True)
            gid = hd * cfg.n_experts + e
            xs = xh[tok, hd]
            gt = bank.expert("gate", gid)(xs, mode, a)
            up = bank.expert("up", gid)(xs, mode, a)
            hid = swiglu7_pair(gt, up, a)
            y = bank.expert("down", gid)(hid, mode, torch.float32)
            out[tok, hd] += probs[hd, tok, slot, None] * y
    return out.to(a)


def moe_mlp(x, lw: LayerWeights, ctx: Ctx):
    """R:2797 MultiHeadMoELayer.forward (+2775) : merge(moe(split(h))) + shared(h) + modality_shared(h), h = pre_norm(x)."""
    cfg, a = ctx.cfg, ctx.pol.act
    n = x.shape[0]
    h = rms_norm(x, lw.t("mlp.pre_norm.weight"), cfg.eps, x.dtype, ctx.mod, 3)
    if ctx.tap_on:
        ctx.taps["mlp_h"] = h.float()  # entrée du MoE après pre_norm (jalon J2)
    moe_in = apply_linear(h, [lw.cr("mlp.split_linear")], ctx, ctx.pol.dense)
    xh = moe_in.view(n, cfg.moe_heads, 256)
    probs, idx, scores = route(xh, lw, cfg)
    if ctx.tap_on:
        ctx.taps["router_idx"], ctx.taps["router_probs"], ctx.taps["router_scores"] = idx, probs, scores
        ctx.taps["moe_in"] = moe_in.float()
    routed = routed_experts(xh, probs, idx, lw.experts(), ctx).reshape(n, -1)
    if ctx.tap_on:
        ctx.taps["routed_out"] = routed.float()
    moe_out = apply_linear(routed, [lw.cr("mlp.merge_linear")], ctx, ctx.pol.dense)
    # experts partagés : fc1 commun et fc1 par modalité, concaténés, un seul swiglu7, puis fc2 chacun
    x1 = apply_linear(h, [lw.cr("mlp.shared_expert_fc1")], ctx, ctx.pol.dense)
    x2 = apply_linear(h, [lw.cr(f"mlp.modality_specific_shared_expert_fc1.{m}") for m in range(3)], ctx, ctx.pol.dense)
    act = swiglu7(torch.cat([x1, x2], -1), a)
    y1 = apply_linear(act[:, :1280].contiguous(), [lw.cr("mlp.shared_expert_fc2")], ctx, ctx.pol.dense)
    y2 = apply_linear(
        act[:, 1280:].contiguous(), [lw.cr(f"mlp.modality_specific_shared_expert_fc2.{m}") for m in range(3)], ctx, ctx.pol.dense
    )
    return moe_out + (y1 + y2)


def layer_forward(x, lw: LayerWeights, ctx: Ctx):
    """R:3017 TransformerLayer.forward. x [N, 12288] (act) -> [N, 12288]."""
    n = x.shape[0]
    s = x.reshape(n, 4, ctx.cfg.hidden)
    h_pre, h_post, h_res = mhc_logits(s, lw, "attn", ctx)
    attn_in = mhc_apply_pre(s, h_pre, lw, "attn", ctx)
    attn_out = attention_block(attn_in, lw, ctx)
    if ctx.tap_on:
        ctx.taps["attn_out"] = attn_out.float()
    s2, post, res = mhc_connect(s, attn_out, h_post, h_res, lw, "attn", ctx)
    if ctx.tap_on:  # taps du jalon J4 : coefficients mHC [N,24] = pre(4) | post(4) | res(4x4 ligne par ligne), après arrondi
        ctx.taps["mhc_attn"] = torch.cat([mhc_pre_coef(h_pre, lw, "attn", ctx).float(), post.float(), res.float().reshape(n, 16)], 1)
        ctx.taps["s2"] = s2.reshape(n, -1).float()
    h_pre, h_post, h_res = mhc_logits(s2, lw, "mlp", ctx)  # calculés sur les flux déjà mis à jour par l'attention
    mlp_in = mhc_apply_pre(s2, h_pre, lw, "mlp", ctx)
    mlp_out = moe_mlp(mlp_in, lw, ctx) if lw.moe else dense_mlp(mlp_in, lw, ctx)
    if ctx.tap_on:
        ctx.taps["mlp_out"] = mlp_out.float()
    s3, post, res = mhc_connect(s2, mlp_out, h_post, h_res, lw, "mlp", ctx)
    if ctx.tap_on:
        ctx.taps["mhc_mlp"] = torch.cat([mhc_pre_coef(h_pre, lw, "mlp", ctx).float(), post.float(), res.float().reshape(n, 16)], 1)
        ctx.taps["mlp_in"] = mlp_in.float()
    return s3.reshape(n, -1)


# ----------------------------------------------------------------------------------------------------------------
# Modèle complet
# ----------------------------------------------------------------------------------------------------------------


def pre_adapter(inp: Inputs, ck: Checkpoint, cfg: Cfg):
    """R:2839 : embedders fp32 par modalité (avec biais) -> [N,12288] ; la table RoPE vient des coords."""
    n = inp.modality.shape[0]
    x = torch.zeros(n, cfg.n_stream * cfg.hidden, dtype=torch.float32)
    for m, name, ch in ((TEXT, "text", cfg.text_ch), (AUDIO, "audio", cfg.audio_ch), (VIDEO, "video", cfg.video_ch)):
        ix = (inp.modality == m).nonzero().flatten()
        if ix.numel():
            w, b = ck.tensor(f"pre_adapter.{name}_embedder.weight"), ck.tensor(f"pre_adapter.{name}_embedder.bias")
            x[ix] = F.linear(inp.tokens[ix][:, :ch], w, b)
    x[:, : cfg.time_dim] = inp.time_emb  # le temps écrase les 64 premiers canaux (flux 0 uniquement)
    rope = rope_table(inp.coords, ck.tensor("pre_adapter.rope.bands"))
    return x, rope


def post_adapter(x: torch.Tensor, inp: Inputs, ck: Checkpoint, cfg: Cfg, taps: dict | None = None) -> torch.Tensor:
    """R:2894 : RMSNorm fp32 (12288) puis linéaire fp32 sur les 4 flux concaténés. Sortie [N,64] fp32 (texte = 0).
    taps (jalon J4) : reçoit `post_h` [N,12288] fp32, la sortie des normes finales (lignes texte = 0)."""
    out = torch.zeros(x.shape[0], max(cfg.video_ch, cfg.audio_ch), dtype=torch.float32)
    for m, name, ch in ((VIDEO, "video", cfg.video_ch), (AUDIO, "audio", cfg.audio_ch)):
        ix = (inp.modality == m).nonzero().flatten()
        if ix.numel():
            h = rms_norm(x[ix].float(), ck.tensor(f"post_adapter.final_norm_{name}.weight"), cfg.eps, torch.float32)
            out[ix, :ch] = F.linear(h, ck.tensor(f"post_adapter.final_linear_{name}.weight"))
            if taps is not None:
                taps.setdefault("post_h", torch.zeros(x.shape[0], x.shape[1]))[ix] = h
    return out


def forward(ck: Checkpoint, inp: Inputs, pol: Policy, cfg: Cfg = Cfg(), layers=None, tap_layers=(), log=None):
    """Forward complet (ou partiel). Renvoie (velocity [N,64] fp32, taps).

    taps : {"x_in": entrée des couches, "layer{i}_out": flux après la couche i (fp32), + pour i dans tap_layers :
    "layer{i}_<attn_out|mlp_out|attn_core_out|router_*|...>"}.
    """
    x, rope = pre_adapter(inp, ck, cfg)
    x = x.to(pol.act)  # R:3130 TransformerBlock.forward : x.to(bfloat16)
    taps = {"x_in": x.float(), "rope": rope}
    for i in range(cfg.num_layers) if layers is None else layers:
        ctx = Ctx(inp, rope, cfg, pol)
        ctx.tap_on = i in tap_layers
        x = layer_forward(x, LayerWeights(ck, i, cfg), ctx)
        taps[f"layer{i}_out"] = x.float()
        taps.update({f"layer{i}_{k}": v for k, v in ctx.taps.items()})
        if log:
            log(i)
    return post_adapter(x, inp, ck, cfg), taps
