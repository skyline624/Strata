"""Self-check for iq_pack.split_merged: qwen4exp's merged weights [a | b] (rows concatenated) come back as the two tensors
the engine reads, in order, with the right shapes and bytes.

    python tools/iq_pack_merged_test.py
"""
import numpy as np

import iq_pack as P

MD = {"qwen4exp.ssm.inner_size": 4096, "qwen4exp.hyper_connection.low_rank": 256}
Q8_ROW = 2048 // 32 * 34     # Q8_0: one row of 2048 columns


def check(name, rows, a, b, a_rows, b_rows):
    raw = np.arange(rows * Q8_ROW, dtype=np.uint32).astype(np.uint8)
    got = P.split_merged(name, [2048, rows], raw, MD)
    assert [g[0] for g in got] == [a, b], got
    assert [g[1] for g in got] == [[2048, a_rows], [2048, b_rows]]
    assert got[0][2].tobytes() == raw[:a_rows * Q8_ROW].tobytes()
    assert got[1][2].tobytes() == raw[a_rows * Q8_ROW:].tobytes()
    assert got[0][2].size + got[1][2].size == raw.size


check("blk.3.attn_qkv_gate.weight", 12288, "blk.3.attn_qkv.weight", "blk.3.attn_gate.weight", 8192, 4096)
check("blk.0.ssm_beta_alpha.weight", 64, "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight", 32, 32)
check("blk.7.hc_attn_down_inject.weight", 260, "blk.7.hc_attn_down.weight", "blk.7.hc_attn_inject.weight", 256, 4)
check("blk.7.hc_ffn_down_inject.weight", 260, "blk.7.hc_ffn_down.weight", "blk.7.hc_ffn_inject.weight", 256, 4)

raw = np.zeros(4 * Q8_ROW, dtype=np.uint8)
assert P.split_merged("blk.3.attn_qkv.weight", [2048, 4], raw, MD) is None            # Flash-Next names: untouched
assert P.split_merged("blk.3.ffn_gate_inp.weight", [2048, 4], raw, MD) is None
assert isinstance(P.split_merged("blk.3.ssm_beta_alpha.weight", [2048, 5], raw, MD), str)        # odd rows
assert isinstance(P.split_merged("blk.3.attn_qkv_gate.weight", [2048, 4], raw, MD), str)         # fewer rows than inner_size
assert isinstance(P.split_merged("blk.3.attn_qkv_gate.weight", [2048, 4], raw, {}), str)         # no metadata
print("iq_pack_merged_test: ok")
