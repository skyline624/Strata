"""Self-check for make_profile.py: a neutral 40 x 256 profile (Qwen4-35B-A3B) in the STRP layout the engine reads.

    python tools/make_profile_test.py
"""
import struct
import tempfile
from pathlib import Path

import make_profile as mp

with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "p.bin"
    ranked, _ = mp.rank_profile([], {}, 256, no_base=True, n_layer=40)
    mp.write_profile(out, ranked, 256, 40)
    blob = out.read_bytes()
    assert blob[:4] == b"STRP" and struct.unpack_from("<5I", blob, 4) == (1, 40, 256, 40 * 256, 40 * 256)
    assert len(blob) == 24 + 4 * 40 * 256 + 4 * 40 * 256         # header, ranked pairs, per-layer slot table
    assert mp.read_profile(out, 256, 40) == ranked and len(set(ranked)) == 40 * 256
    assert max(layer for layer, _ in ranked) == 39
    try:
        mp.read_profile(out)                                        # the default 48 x 512 must refuse it
    except SystemExit:
        pass
    else:
        raise AssertionError("a 40 x 256 profile was read as 48 x 512")
print("make_profile_test: ok")
