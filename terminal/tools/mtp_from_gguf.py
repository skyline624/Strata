"""tools/mtp_from_gguf.py - the MTP draft layer's runtime files (`--mtp <rt_dir>`) cut from the MTP block inside a qwen4exp GGUF.

llama.cpp's qwen4exp conversion keeps the checkpoint's `mtp.*` layer as block `blk.<trunk>.*` of the model file (Qwen4-35B-A3B:
`blk.40`, block_count 41 - nextn_predict_layers 1), so unlike tools/mtp_fetch.py + mtp_pack.py + mtp_rt.py nothing is downloaded:

    python tools/mtp_from_gguf.py --gguf <model>-00001-of-0000N.gguf --out {dataDir}/mtp/qwen4-35b-rt

Writes what tools/mtp_rt.py writes, under the same names (engine/src/core/mtp.cpp reads them):
  dense.bin / dense.txt   the layer's other tensors: Q8_0 projections as stored (a Q8_0 row is a byte range; anything else is requantized),
                          the hyper-connection and router weights as BF16 (the GGUF holds them Q8_0 / F32), the norms as F32.
                          Norms are copied as stored: llama.cpp's converter already added the Gemma "+1" that mtp_rt.py adds itself.
  experts.bin / experts.txt   the routed experts as they are in the file (`format native`: [gate rows | up rows | down rows] per expert).
No draft_vocab.bin: the draft head then runs over the whole vocabulary (tools/draft_vocab.py makes a subset for it).
The indexer tensors are not written: the draft layer attends densely and never reads them.

How llama.cpp merged the checkpoint's tensors (conversion/qwen4exp.py):
  nextn.eh_proj [2N in, N out]   = cat([fc_embedding, fc_hidden], dim=1): each row is the fc_embedding row, then the fc_hidden row
  hc_{attn,ffn}_down_inject      = [down (hc_lr rows) | inject (hc rows)] on the output rows (iq_pack.split_merged)
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None   # see mtp_rt.py

import argparse
import re
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402
import iq_pack as P  # noqa: E402

# rt name -> GGUF name (blk.<L>. prefix dropped)
Q8 = {"self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
      "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
      "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight", "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
      "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight"}
BF16 = {"mlp.gate.weight": "ffn_gate_inp.weight", "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
        "attn_hyper_connection.input_mix_weight_up.weight": "hc_attn_up.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight": "hc_ffn_up.weight",
        "hyper_connection_mixer.input_mix_weight_down.weight": "nextn.hc_head_down.weight",
        "hyper_connection_mixer.input_mix_weight_up.weight": "nextn.hc_head_up.weight"}
F32 = {"self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
       "attn_hyper_connection.hc_norm.weight": "hc_attn_norm.weight", "mlp_hyper_connection.hc_norm.weight": "hc_ffn_norm.weight",
       "hyper_connection_mixer.hc_norm.weight": "nextn.hc_head_norm.weight",
       "pre_fc_norm_embedding.weight": "nextn.enorm.weight", "pre_fc_norm_hidden.weight": "nextn.hnorm.weight"}
# merged [down | inject] tensors -> the rt names of the two halves
SPLIT = {"hc_attn_down_inject.weight": ("attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight"),
         "hc_ffn_down_inject.weight": ("mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight")}
EH_PROJ = "nextn.eh_proj.weight"
EXPERTS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


def bf16_bytes(values: np.ndarray) -> bytes:
    """float32 -> BF16, round to nearest even (ggml's conversion)."""
    v = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(v).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    u = v.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def q8_bytes(raw: np.ndarray, type_name: str, rows: int, cols: int, c0: int = 0, c1: int | None = None) -> bytes:
    """Q8_0 bytes of columns [c0, c1) of a [rows, cols] matrix: the stored blocks when it is Q8_0 (a byte range per row), else requantized."""
    c1 = cols if c1 is None else c1
    if c0 % 32 or c1 % 32 or cols % 32:
        raise ValueError(f"columns [{c0}, {c1}) of {cols} are not whole Q8_0 blocks")
    if type_name == "Q8_0":
        return np.ascontiguousarray(raw.reshape(rows, cols // 32 * 34)[:, c0 // 32 * 34:c1 // 32 * 34]).tobytes()
    from mtp_rt import q8_0
    return q8_0(P.dequantize(raw, type_name).reshape(rows, cols)[:, c0:c1])


def expert_blobs(gate: np.ndarray, up: np.ndarray, down: np.ndarray):
    """[n_expert, rows, row_bytes] arrays -> one NativeExpertLayout blob per expert: gate rows, up rows, down rows."""
    for e in range(gate.shape[0]):
        yield gate[e].tobytes() + up[e].tobytes() + down[e].tobytes()


class Layer:
    """The tensors of block `blk.<index>.` over every shard: GGUF name (without the prefix) -> (TensorInfo, raw bytes)."""

    def __init__(self, first: Path, index: int | None):
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        paths = [first] if not m else [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, int(m.group(2))))
                                       for i in range(1, int(m.group(2)) + 1)]
        files = [G.GGUFFile(p) for p in paths]
        self.md = files[0].metadata
        arch = self.md.get("general.architecture")
        n_mtp = int(self.md.get(f"{arch}.nextn_predict_layers", 0))
        if n_mtp < 1:
            raise SystemExit(f"{first.name}: nextn_predict_layers is {n_mtp}; the file has no MTP layer")
        self.index = int(self.md[f"{arch}.block_count"]) - n_mtp if index is None else index
        self.arch = arch
        self.t = {}
        prefix = f"blk.{self.index}."
        for p, g in zip(paths, files):
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                if t.name.startswith(prefix):
                    n = t.expected_bytes()
                    if n is None or g.data_start + t.offset + n > mm.size:
                        raise SystemExit(f"{p.name}: unsupported or truncated tensor {t.name}")
                    self.t[t.name[len(prefix):]] = (t, mm[g.data_start + t.offset: g.data_start + t.offset + n])
        self.used = set()

    def get(self, name: str):
        if name not in self.t:
            raise SystemExit(f"blk.{self.index}.{name} is missing; the block holds: {', '.join(sorted(self.t))}")
        self.used.add(name)
        return self.t[name]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="shard 1 of the model (the others are found by their names)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, help="the MTP block's index (default: block_count - nextn_predict_layers)")
    a = ap.parse_args()
    L = Layer(Path(a.gguf), a.layer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    items = []   # (rt name, kind, rows, cols, bytes)
    for rt, name in Q8.items():
        t, raw = L.get(name)
        items.append((rt, "q8_0", t.shape[1], t.shape[0], q8_bytes(raw, t.type_name, t.shape[1], t.shape[0])))
    t, raw = L.get(EH_PROJ)
    n = t.shape[1]
    if t.shape[0] != 2 * n:
        raise SystemExit(f"{EH_PROJ} is [{t.shape[0]}, {n}]; expected [2 * n_embd, n_embd]")
    items.append(("fc_embedding.weight", "q8_0", n, n, q8_bytes(raw, t.type_name, n, 2 * n, 0, n)))
    items.append(("fc_hidden.weight", "q8_0", n, n, q8_bytes(raw, t.type_name, n, 2 * n, n, 2 * n)))
    for rt, name in BF16.items():
        t, raw = L.get(name)
        items.append((rt, "bf16", t.shape[1] if len(t.shape) > 1 else 1, t.shape[0], bf16_bytes(P.dequantize(raw, t.type_name))))
    for name, halves in SPLIT.items():
        t, raw = L.get(name)
        parts = P.split_merged("blk.0." + name, t.shape, raw, L.md)
        if isinstance(parts, str):
            raise SystemExit(parts)
        for (_, shape, half), rt in zip(parts, halves):
            items.append((rt, "bf16", shape[1], shape[0], bf16_bytes(P.dequantize(half, t.type_name))))
    for rt, name in F32.items():
        t, raw = L.get(name)
        v = np.ascontiguousarray(P.dequantize(raw, t.type_name), dtype=np.float32)
        items.append((rt, "f32", 1, v.size, v.tobytes()))
    off = 0
    lines = []
    with open(out / "dense.bin", "wb") as f:
        for rt, kind, rows, cols, raw in items:
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{rt} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (tg, rg), (tu, ru), (td, rd) = (L.get(n) for n in EXPERTS)
    ne = tg.shape[2]
    ff, emb = tg.shape[1], tg.shape[0]
    if tu.type_name != tg.type_name or tu.shape != tg.shape or td.shape != [ff, emb, ne]:
        raise SystemExit(f"expert tensors disagree: gate {tg.shape} {tg.type_name}, up {tu.shape} {tu.type_name}, down {td.shape}")
    gu_row = tg.expected_bytes() // (ne * ff)
    d_row = td.expected_bytes() // (ne * emb)
    blob = 2 * ff * gu_row + emb * d_row
    with open(out / "experts.bin", "wb") as f:
        for b in expert_blobs(rg.reshape(ne, ff, gu_row), ru.reshape(ne, ff, gu_row), rd.reshape(ne, emb, d_row)):
            assert len(b) == blob, len(b)
            f.write(b)
    ids = {v: k for k, v in G.GGML_TYPES.items()}
    (out / "experts.txt").write_text(
        f"format native\ngu_type {ids[tg.type_name]}\nd_type {ids[td.type_name]}\nn_expert {ne}\nn_embd {emb}\nn_ff {ff}\nblob_bytes {blob}\n",
        encoding="utf-8")
    left = sorted(set(L.t) - L.used)
    print(f"{out}: dense.bin {off} B ({len(lines)} tensors), experts.bin {ne * blob} B ({ne} x {tg.type_name}/{td.type_name}, n_embd {emb}, n_ff {ff})")
    print("not written (the draft layer does not read them): " + (", ".join(left) or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
