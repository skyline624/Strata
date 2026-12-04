"""Self-check for mtp_from_gguf: the BF16 rounding, the eh_proj column split and the expert blob order.

    python tools/mtp_from_gguf_test.py
"""
import numpy as np

import mtp_from_gguf as M

# BF16: nearest-even on the 16 dropped bits (a tie goes to the even mantissa), exact values unchanged
u = np.array([0x3F800000, 0x3F808000, 0x3F818000, 0x3F80C000], dtype=np.uint32)   # 1.0, tie -> even (down), tie -> even (up), above a tie
got = np.frombuffer(M.bf16_bytes(u.view(np.float32)), dtype=np.uint16)
assert got.tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81], [hex(x) for x in got]

# eh_proj [2N in, N out]: each stored row is the fc_embedding row, then the fc_hidden row (Q8_0: 34 bytes per 32 columns)
rows, n = 3, 64
raw = np.arange(rows * (2 * n // 32 * 34), dtype=np.uint32).astype(np.uint8)
half = n // 32 * 34
emb, hid = M.q8_bytes(raw, "Q8_0", rows, 2 * n, 0, n), M.q8_bytes(raw, "Q8_0", rows, 2 * n, n, 2 * n)
r = raw.reshape(rows, 2 * half)
assert emb == r[:, :half].tobytes() and hid == r[:, half:].tobytes() and len(emb) == rows * half

# one expert blob = gate rows, up rows, down rows
g = np.full((2, 4, 6), 1, dtype=np.uint8)
u_ = np.full((2, 4, 6), 2, dtype=np.uint8)
d = np.full((2, 8, 3), 3, dtype=np.uint8)
blobs = list(M.expert_blobs(g, u_, d))
assert len(blobs) == 2 and blobs[1] == bytes([1] * 24 + [2] * 24 + [3] * 24)

# the whole tool on a tiny qwen4exp-shaped file: blk.2 is the MTP block (block_count 3 - nextn_predict_layers 1)
import sys
import tempfile
from pathlib import Path

import gguf_writer as W
import iq_pack as P
from mtp_rt import q8_0

W.TYPE_IDS["Q8_0"] = 8
rng = np.random.default_rng(0)
N, NE, FF, HC, LR, HD = 64, 4, 32, 4, 32, 32
HCN = HC * N
tens = {}


def q8(name, rows, cols):
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    tens[name] = (x, [cols, rows], "Q8_0", q8_0(x))


def f32(name, *shape):
    x = rng.standard_normal(shape[::-1]).astype(np.float32)
    tens[name] = (x, list(shape), "F32", x.tobytes())


for n, rows, cols in [("attn_q", 4 * HD, N), ("attn_k", HD, N), ("attn_v", HD, N), ("attn_output", N, 2 * HD),
                      ("ffn_gate_shexp", FF, N), ("ffn_up_shexp", FF, N), ("ffn_down_shexp", N, FF),
                      ("hc_attn_down_inject", LR + HC, HCN), ("hc_attn_up", HCN, LR), ("hc_ffn_down_inject", LR + HC, HCN),
                      ("hc_ffn_up", HCN, LR), ("nextn.eh_proj", N, 2 * N), ("nextn.hc_head_down", LR, HCN), ("nextn.hc_head_up", HCN, LR)]:
    q8(n + ".weight", rows, cols)
for n, size in [("attn_q_norm", HD), ("attn_k_norm", HD), ("hc_attn_norm", HCN), ("hc_ffn_norm", HCN), ("nextn.hc_head_norm", HCN),
                ("nextn.enorm", N), ("nextn.hnorm", HCN), ("ffn_gate_inp_shexp", N)]:
    f32(n + ".weight", size)
f32("ffn_gate_inp.weight", N, NE)
for n, rows, cols in [("ffn_gate_exps", FF, N), ("ffn_up_exps", FF, N), ("ffn_down_exps", N, FF)]:
    x = rng.standard_normal((NE, rows, cols)).astype(np.float32)
    tens[n + ".weight"] = (x, [cols, rows, NE], "Q8_0", q8_0(x.reshape(-1, cols)))

w = W.GGUFWriter()
w.add("general.architecture", "qwen4exp")
w.add("qwen4exp.block_count", 3)
w.add("qwen4exp.nextn_predict_layers", 1)
w.add("qwen4exp.hyper_connection.low_rank", LR)
for name, (_, shape, t, raw) in tens.items():
    w.tensors.append(W._Tensor("blk.2." + name, shape, t, raw))
with tempfile.TemporaryDirectory() as d:
    src, out = Path(d) / "m.gguf", Path(d) / "rt"
    w.write(src)
    sys.argv = ["mtp_from_gguf", "--gguf", str(src), "--out", str(out)]
    assert M.main() == 0
    dense = {l.split()[0]: l.split() for l in (out / "dense.txt").read_text().splitlines()}
    blob = (out / "dense.bin").read_bytes()

    def read(name):
        _, kind, rows, cols, off, n = dense[name]
        raw = np.frombuffer(blob, dtype=np.uint8, count=int(n), offset=int(off))
        assert (int(rows), int(cols)) == shapes[name], (name, rows, cols)
        return kind, raw

    shapes = {"fc_embedding.weight": (N, N), "fc_hidden.weight": (N, N), "self_attn.q_proj.weight": (4 * HD, N),
              "self_attn.o_proj.weight": (N, 2 * HD), "mlp.shared_expert.down_proj.weight": (N, FF), "mlp.gate.weight": (NE, N),
              "mlp.shared_expert_gate.weight": (1, N), "attn_hyper_connection.input_mix_weight_down.weight": (LR, HCN),
              "attn_hyper_connection.block_inject_weight.weight": (HC, HCN), "mlp_hyper_connection.input_mix_weight_up.weight": (HCN, LR),
              "hyper_connection_mixer.input_mix_weight_down.weight": (LR, HCN), "hyper_connection_mixer.hc_norm.weight": (1, HCN),
              "pre_fc_norm_hidden.weight": (1, HCN), "self_attn.q_norm.weight": (1, HD)}
    assert len(dense) == 7 + 2 + 6 + 4 + 7 and not set(shapes) - set(dense)
    eh = tens["nextn.eh_proj.weight"][0]
    for name, cols in (("fc_embedding.weight", slice(0, N)), ("fc_hidden.weight", slice(N, 2 * N))):
        kind, raw = read(name)
        want = P.dequantize(np.frombuffer(tens["nextn.eh_proj.weight"][3], dtype=np.uint8), "Q8_0").reshape(N, 2 * N)[:, cols]
        assert kind == "q8_0" and np.array_equal(P.dequantize(raw, "Q8_0").reshape(N, N), want)
    kind, raw = read("attn_hyper_connection.block_inject_weight.weight")
    inj = P.dequantize(np.frombuffer(tens["hc_attn_down_inject.weight"][3], dtype=np.uint8), "Q8_0").reshape(LR + HC, HCN)[LR:]
    assert kind == "bf16" and np.allclose((raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(HC, HCN), inj, rtol=1 / 128)
    kind, raw = read("self_attn.q_norm.weight")
    assert kind == "f32" and np.array_equal(raw.view(np.float32), tens["attn_q_norm.weight"][0])   # copied as stored, no "+1"
    meta = dict(l.split() for l in (out / "experts.txt").read_text().splitlines())
    assert meta == {"format": "native", "gu_type": "8", "d_type": "8", "n_expert": str(NE), "n_embd": str(N), "n_ff": str(FF),
                    "blob_bytes": str(2 * FF * 34 * N // 32 + N * 34 * FF // 32)}, meta
    ex = (out / "experts.bin").read_bytes()
    b = int(meta["blob_bytes"])
    assert len(ex) == NE * b and ex[b:b + 34] == tens["ffn_gate_exps.weight"][3][FF * N // 32 * 34:][:34]
print("mtp_from_gguf_test: ok")
