"""CRC-32 par tenseur (zlib) calculé depuis les safetensors seuls, pour comparer à `strata-magi2 checksum` (jalon J1).

Indépendant du code C++ : l'en-tête est relu ici avec struct + json, aucun torch.

    python check_checksums.py INDEX.json --layer 0                      # imprime "nom octets crc"
    python check_checksums.py INDEX.json --layer 0 --compare cpp.txt    # compare à la sortie de `strata-magi2 checksum`
    python check_checksums.py INDEX.json --summary                      # nombre de tenseurs et octets, total et par couche
"""
import argparse
import json
import os
import re
import struct
import sys
import zlib
from collections import defaultdict


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


def layer_of(name):
    m = re.match(r"block\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else "global"


def tensors(index):
    root = os.path.dirname(os.path.abspath(index))
    wm = json.load(open(index))["weight_map"]
    for fn in sorted(set(wm.values())):
        start, h = read_header(os.path.join(root, fn))
        for name, t in h.items():
            yield os.path.join(root, fn), start, name, t


def crc(path, start, t, chunk=64 << 20):
    b, e = t["data_offsets"]
    c = 0
    with open(path, "rb") as f:
        f.seek(start + b)
        left = e - b
        while left:
            buf = f.read(min(chunk, left))
            assert buf, "lecture courte"
            c = zlib.crc32(buf, c)
            left -= len(buf)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index")
    ap.add_argument("--layer", help="N ou 'global'")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--compare", help="sortie texte de `strata-magi2 checksum`")
    a = ap.parse_args()

    if a.summary:
        n, total, per = 0, 0, defaultdict(lambda: [0, 0])
        for _, _, name, t in tensors(a.index):
            nb = t["data_offsets"][1] - t["data_offsets"][0]
            n, total = n + 1, total + nb
            p = per[layer_of(name)]
            p[0] += 1
            p[1] += nb
        print(f"tensors: {n}\ntensor bytes: {total}")
        for l in sorted(per, key=lambda x: (x == "global", x if x != "global" else 0)):
            print(f"  layer {l}: {per[l][0]} tensors {per[l][1]} bytes")
        return 0

    want = "global" if a.layer == "global" else int(a.layer)
    mine = {}
    for path, start, name, t in tensors(a.index):
        if layer_of(name) == want:
            b, e = t["data_offsets"]
            mine[name] = (e - b, crc(path, start, t))
    for name in sorted(mine):
        print(f"{name} {mine[name][0]} {mine[name][1]:08x}")
    if not a.compare:
        return 0

    theirs = {}
    for line in open(a.compare):
        p = line.split()
        if len(p) >= 6 and p[0] == "T":   # T name dtype shape bytes host=.. [gpu=.. OK]
            host = next(x for x in p if x.startswith("host="))[5:]
            theirs[p[1]] = (int(p[4]), host)
    bad = [n for n in set(mine) | set(theirs) if n not in mine or n not in theirs or mine[n][0] != theirs[n][0] or "%08x" % mine[n][1] != theirs[n][1]]
    print(f"python vs C++ host: {'all match' if not bad else 'MISMATCH'} ({len(mine)} python tensors, {len(theirs)} C++ tensors, {len(bad)} differences)", file=sys.stderr)
    return 1 if bad or not mine else 0


if __name__ == "__main__":
    sys.exit(main())
