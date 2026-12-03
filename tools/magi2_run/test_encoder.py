"""CPU checks of text_encoder.py (no GPU: the script refuses to run with a visible CUDA device).

  1. tokenizer: a few strings, the added tokens.
  2. layer semantics: on a tiny random Qwen3_5TextModel, the layer-major loop of run_layers gives exactly hidden_states[-3] of the model's own forward.
  3. real weights, K layers (default 4: three linear-attention layers and the first full-attention one): reference = the layers dequantized in fp32 and run one at a time
     in fp32; tested = the production path (bf16 weights, streamed).  Prints the relative L2 error after each layer.
  4. --full: all 62 layers on a short prompt, fp32 reference against the production path in bf16 (minutes, ~6 GB of RAM).

  CUDA_VISIBLE_DEVICES= python test_encoder.py [--layers 4] [--full]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import text_encoder as te  # noqa: E402


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def test_tokenizer():
    tk = te.load_tokenizer()
    for s in ["Hello world", "A red fox in snow.", "你好，世界 hello", "<|im_start|>user\nhi<|im_end|>", " 12345", "<think>"]:
        e = tk.encode(s, add_special_tokens=False)
        print(f"  {s!r}: {e.ids}  -> {tk.decode(e.ids)!r}")
    assert tk.encode("<|im_start|>", add_special_tokens=False).ids == [248045], "added token <|im_start|> must be id 248045"
    assert tk.decode(tk.encode("Hello world", add_special_tokens=False).ids) == "Hello world"
    assert tk.encode("x" * 30000, add_special_tokens=False).ids.__len__() <= te.MAX_TOKENS
    print("tokenizer: ok")


def test_semantics():
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                            rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 2]})
    model = Qwen3_5TextModel(cfg).eval()
    for p in model.parameters():   # the random init is near zero: make the layers matter
        p.data.normal_(0, 0.2) if p.dim() > 1 else None
    ids = torch.randint(0, 300, (1, 23))
    with torch.inference_mode():
        ref = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        assert len(ref) == 9
        h = [model.embed_tokens(ids)]
        n = 8 - te.SKIP_LAYER
        for _, h in te.run_layers(lambda i: model.layers[i], n, h, model.rotary_emb):
            pass
        print(f"  hidden_states[-3] vs run_layers({n} layers): max abs diff {float((h[0] - ref[-3]).abs().max()):.3e} (|ref| max {float(ref[-3].abs().max()):.2f})")
        assert torch.allclose(h[0], ref[-3], atol=1e-5, rtol=1e-5)
        # two sequences in one layer-major pass = each alone
        ids2 = torch.randint(0, 300, (1, 9))
        both = [model.embed_tokens(ids), model.embed_tokens(ids2)]
        for _, both in te.run_layers(lambda i: model.layers[i], n, both, model.rotary_emb):
            pass
        ref2 = model(input_ids=ids2, output_hidden_states=True, use_cache=False).hidden_states[-3]
        assert torch.allclose(both[1], ref2, atol=1e-5, rtol=1e-5) and torch.allclose(both[0], ref[-3], atol=1e-5, rtol=1e-5)
    print("semantics: ok (the loop is the model's forward up to hidden_states[-3], for one sequence and for two)")


def test_real(n_layers: int, prompt: str):
    tk = te.load_tokenizer()
    ids = torch.tensor([tk.encode(prompt, add_special_tokens=False).ids])
    print(f"  prompt {prompt!r}: {ids.shape[1]} tokens")
    cfg = te.qwen_config(64)
    t0 = time.time()
    ref_ck = te.Int8Checkpoint(te.CKPT, cfg, "cpu", torch.float32)
    prod_ck = te.Int8Checkpoint(te.CKPT, cfg, "cpu", torch.bfloat16)
    ref = [ref_ck.embed(ids)]
    prod = [prod_ck.embed(ids)]
    print(f"  embeddings: bf16 vs fp32 rel L2 {rel(prod[0], ref[0]):.2e}; norm {float(ref[0].norm()):.2f}")
    with torch.inference_mode():
        g_ref = te.run_layers(ref_ck.layer, n_layers, ref, ref_ck.rotary)
        g_prod = te.run_layers(prod_ck.layer, n_layers, prod, prod_ck.rotary)
        for i in range(n_layers):
            _, r = next(g_ref)
            _, p = next(g_prod)
            ok = bool(torch.isfinite(p[0]).all() and torch.isfinite(r[0]).all())
            print(f"  layer {i:2d} ({cfg.layer_types[i][:6]}): rel L2 bf16 vs fp32 {rel(p[0], r[0]):.3e}  |h| fp32 {float(r[0].norm()):9.2f}  max|h| {float(r[0].abs().max()):9.2f}  finite {ok}  ({time.time() - t0:.0f} s)")
            assert ok
    return rel(p[0], r[0])


def main():
    if torch.cuda.is_available():
        sys.exit("test_encoder: a CUDA device is visible; run with CUDA_VISIBLE_DEVICES= (these checks are CPU only)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    test_tokenizer()
    test_semantics()
    test_real(a.layers, "A red fox runs through the snow, then stops and looks at the camera.")
    if a.full:
        e = test_real(62, "A red fox runs through the snow.")
        print(f"full: relative L2 of the 62-layer output, bf16 streamed vs fp32: {e:.3e}")


if __name__ == "__main__":
    main()
