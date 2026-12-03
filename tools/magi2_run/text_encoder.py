"""J6, step 1: prompt and negative prompt -> hidden_states[-3] of Qwen3.5-27B, in the file `strata-magi2 generate` reads.

What SandAI does (inference/model/qwen35.py Qwen35TextEncoder.encode, inference_engine.py initialize_text_encoder with skip_layer=2):
  JSON prompts with a `global_layer` key are flattened by json_to_compact_markdown; the prompt is tokenized as it is (no chat template,
  no BOS), cut at 7000 tokens, run through Qwen3_5TextModel in bf16, and `hidden_states[-3]` is kept.  hidden_states has 65 entries
  (embeddings, the output of layers 0..62, the normed output of layer 63), so [-3] is the output of layer 61: layers 62, 63 and the final
  norm are never run here.  The negative prompt (DEFAULT_NEGATIVE_PROMPT of inference_engine.py, or $NEGATIVE_PROMPT) goes through the same way.

How it fits in 24 GB: the checkpoint is int8 ConvRot (~28 GB).  The model is walked layer by layer: a layer's int8 weights are read from the
file, dequantized on the card (convrot.dequantize, then bf16, the dtype SandAI runs) into one reusable layer object, and both sequences go through it
before the next layer is read, so the file is read once.  Nothing but the hidden states of the two sequences stays on the card (a few hundred MB at 7000 tokens).
The layer maths is transformers' own Qwen3_5DecoderLayer.

Output (safetensors): cond [Lc, 5120] bf16, uncond [Lu, 5120] bf16, lens int64 [2].

  CUDA_VISIBLE_DEVICES=0 python text_encoder.py --prompt "..." --out emb.safetensors          (GPU; --device cpu works, slowly)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")        # nothing here may touch the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MAGI2_ROOT", "/mnt/donnees/serveur-ia-dev/magi2")
SANDAI = os.environ.get("MAGI2_SANDAI", f"{ROOT}/ref/sandai")
sys.path.insert(0, SANDAI)
sys.path.insert(0, os.path.join(HERE, "..", "magi2_ref"))
from convrot import dequantize, parse_comfy_quant  # noqa: E402

CKPT = f"{ROOT}/weights/qwen3.5-27b-int8/text_encoders/qwen3.5_27b_int8_convrot.safetensors"
HF_DIR = f"{ROOT}/weights/qwen3.5-27b-hf"   # config.json + tokenizer.json of Qwen/Qwen3.5-27B
MAX_TOKENS = 7000
SKIP_LAYER = 2
PFX = "model.language_model."


def qwen_config(n_layers: int = 64):
    """Qwen3.5-27B text config: the text_config of Qwen/Qwen3.5-27B's config.json, cut to its first n_layers layers."""
    from transformers import Qwen3_5TextConfig

    c = json.load(open(f"{HF_DIR}/config.json"))["text_config"]
    c["layer_types"] = c["layer_types"][:n_layers]
    c["num_hidden_layers"] = n_layers
    return Qwen3_5TextConfig(**c)


# ---------------------------------------------------------------------------------------------------------------- tokenizer
def load_tokenizer(d: str = HF_DIR):
    """Qwen's own tokenizer.json, as SandAI loads it (Qwen35TextEncoder.__init__): the CJK isolating split in front of the pre-tokenizer, truncation at 7000."""
    from tokenizers import Regex, Tokenizer, pre_tokenizers

    tk = Tokenizer.from_file(f"{d}/tokenizer.json")
    cjk = pre_tokenizers.Split(
        pattern=Regex(r"([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ𠀀-𯿿])"), behavior="isolated")
    tk.pre_tokenizer = pre_tokenizers.Sequence([cjk, tk.pre_tokenizer])
    tk.enable_truncation(max_length=MAX_TOKENS)
    return tk


# ---------------------------------------------------------------------------------------------------------------- prompts
def sandai_default_negative_prompt() -> str:
    """DEFAULT_NEGATIVE_PROMPT of inference_engine.py, evaluated from its source (three string assignments and two +=), or $NEGATIVE_PROMPT like SandAI."""
    if "NEGATIVE_PROMPT" in os.environ:
        return os.environ["NEGATIVE_PROMPT"]
    tree = ast.parse(open(f"{SANDAI}/inference/pipeline/inference_engine.py", encoding="utf-8").read())
    text = ""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DEFAULT_NEGATIVE_PROMPT" for t in node.targets):
            text = ast.literal_eval(node.value)
        elif isinstance(node, ast.AugAssign) and getattr(node.target, "id", "") == "DEFAULT_NEGATIVE_PROMPT":
            text += ast.literal_eval(node.value)
    if not text:
        raise RuntimeError("DEFAULT_NEGATIVE_PROMPT not found in inference_engine.py")
    return text


def normalize_prompt(prompt: str) -> str:
    """Qwen35TextEncoder._normalize_prompt."""
    from inference.model.qwen35 import json_to_compact_markdown

    try:
        if isinstance(json.loads(prompt), (dict, list)):
            return json_to_compact_markdown(prompt)
    except (json.JSONDecodeError, TypeError):
        pass
    return prompt


# ---------------------------------------------------------------------------------------------------------------- the layers
@torch.inference_mode()
def run_layers(get_layer, n_layers: int, hidden: list[torch.Tensor], rotary) -> list[torch.Tensor]:
    """Qwen3_5TextModel.forward for text only (positions 0..L-1 on the three rope axes, no padding, no cache), but layer-major over several
    sequences: layer i is fetched once and applied to every sequence.  With attention_mask=None the attention is causal (sdpa) and the
    linear-attention layers see no padding, which is what the model's masks come to without padding."""
    pos = [torch.arange(h.shape[1], device=h.device).view(1, 1, -1) for h in hidden]
    pe = [rotary(h, p.expand(3, 1, -1)) for h, p in zip(hidden, pos)]
    for i in range(n_layers):
        layer = get_layer(i)
        for k in range(len(hidden)):
            hidden[k] = layer(hidden[k], position_embeddings=pe[k], attention_mask=None, position_ids=pos[k][0])
        yield i, hidden


class Int8Checkpoint:
    """The int8 ConvRot Qwen3.5 file, one layer at a time."""

    def __init__(self, path: str, cfg, device: str, dtype: torch.dtype):
        from transformers import Qwen3_5TextModel
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

        self.f = safe_open(path, framework="pt", device="cpu")
        self.cfg, self.device, self.dtype = cfg, device, dtype
        self.keys = list(self.f.keys())
        with torch.device("meta"):
            Qwen3_5TextModel(cfg)   # settles cfg._attn_implementation the way the model does (sdpa); the object itself is not needed
            self.proto = {}
            for i, t in enumerate(cfg.layer_types):
                if t not in self.proto:
                    self.proto[t] = (i, Qwen3_5DecoderLayer(cfg, i))
        for t, (i, m) in list(self.proto.items()):
            self.proto[t] = (i, m.to(dtype).to_empty(device=device).eval().requires_grad_(False))
        self.rotary = Qwen3_5TextRotaryEmbedding(cfg).to(device)
        self.loaded = -1

    def linear(self, name: str) -> torch.Tensor:
        """name.weight int8 + .weight_scale + .comfy_quant -> W in the model dtype on the device (fp32 dequantization, then the cast)."""
        q = self.f.get_tensor(name + ".weight").to(self.device)
        s = self.f.get_tensor(name + ".weight_scale").to(self.device)
        g = int(parse_comfy_quant(self.f.get_tensor(name + ".comfy_quant"))["convrot_groupsize"])
        return dequantize(q, s, g).to(self.dtype)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """embed_tokens is int8 ConvRot as well: only the rows of the tokens are dequantized."""
        name = PFX + "embed_tokens"
        idx = ids.reshape(-1).cpu()
        q = self.f.get_tensor(name + ".weight")[idx].to(self.device)
        s = self.f.get_tensor(name + ".weight_scale")[idx].to(self.device)
        g = int(parse_comfy_quant(self.f.get_tensor(name + ".comfy_quant"))["convrot_groupsize"])
        return dequantize(q, s, g).to(self.dtype).reshape(1, -1, q.shape[-1])

    def layer(self, i: int):
        if i == self.loaded:
            return self.proto[self.cfg.layer_types[i]][1]
        m = self.proto[self.cfg.layer_types[i]][1]
        p = f"{PFX}layers.{i}."
        sd = {}
        for key in self.keys:
            if not key.startswith(p) or key.endswith((".weight_scale", ".comfy_quant")):
                continue
            rel = key[len(p):]
            t = self.f.get_slice(key)
            if t.get_dtype() == "I8":
                sd[rel] = self.linear(key[: -len(".weight")])
            else:
                sd[rel] = self.f.get_tensor(key).to(self.device, self.dtype)
        m.load_state_dict(sd, strict=True)
        self.loaded = i
        return m


def hidden_for(ckpt: Int8Checkpoint, ids: list[torch.Tensor], n_layers: int, log=None) -> list[torch.Tensor]:
    hidden = [ckpt.embed(i.to(ckpt.device)) for i in ids]
    for i, hidden in run_layers(ckpt.layer, n_layers, hidden, ckpt.rotary):
        if log and (i % 8 == 7 or i == n_layers - 1):
            log(f"  layer {i + 1}/{n_layers}")
    return hidden


def encode(prompts: list[str], ckpt_path: str = CKPT, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, n_total: int = 64, log=print) -> list[torch.Tensor]:
    """hidden_states[-(SKIP_LAYER + 1)] of each prompt, [1, L, 5120] in `dtype`, on the CPU."""
    tk = load_tokenizer()
    ids = [torch.tensor([tk.encode(normalize_prompt(p), add_special_tokens=False).ids]) for p in prompts]
    log("tokens: " + ", ".join(str(i.shape[1]) for i in ids))
    ckpt = Int8Checkpoint(ckpt_path, qwen_config(n_total), device, dtype)
    out = hidden_for(ckpt, ids, n_total - SKIP_LAYER, log)
    return [h.cpu() for h in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt")
    g.add_argument("--prompt-file")
    ap.add_argument("--negative", default=None, help="negative prompt (default: SandAI's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    prompt = a.prompt if a.prompt is not None else open(a.prompt_file, encoding="utf-8").read().strip()
    negative = a.negative if a.negative is not None else sandai_default_negative_prompt()
    t0 = time.time()
    cond, uncond = encode([prompt, negative], a.ckpt, a.device)
    save_file({"cond": cond[0].contiguous(), "uncond": uncond[0].contiguous(), "lens": torch.tensor([cond.shape[1], uncond.shape[1]], dtype=torch.int64)}, a.out)
    print(f"text_encoder: cond {tuple(cond.shape[1:])}, uncond {tuple(uncond.shape[1:])} -> {a.out} ({time.time() - t0:.0f} s)")
    if a.device.startswith("cuda"):
        print(f"text_encoder: peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
