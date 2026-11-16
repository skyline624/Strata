"""Regenerate the gRPC stubs in src/serveur_ia_engine/proto from the repo's protos/ directory.

Usage: python scripts/generate.py   (needs grpcio-tools; CI runs it and fails on any git diff)
"""

import re
import shutil
import sys
from pathlib import Path

from grpc_tools import protoc

SDK = Path(__file__).resolve().parents[1]
PROTOS = SDK.parents[1] / "protos"
OUT = SDK / "src" / "serveur_ia_engine" / "proto"


def main() -> int:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    files = sorted(p.relative_to(PROTOS).as_posix() for p in PROTOS.rglob("*.proto"))
    args = ["protoc", f"-I{PROTOS}", f"--python_out={OUT}", f"--pyi_out={OUT}", f"--grpc_python_out={OUT}", *files]
    if protoc.main(args) != 0:
        return 1

    # protoc emits absolute imports ("from engine.v1 import x_pb2"); make them relative.
    for grpc_file in OUT.rglob("*_pb2_grpc.py"):
        text = grpc_file.read_text(encoding="utf-8")
        text = re.sub(r"^from \w+\.v1 import (\w+_pb2) as", r"from . import \1 as", text, flags=re.M)
        grpc_file.write_text(text, encoding="utf-8", newline="\n")

    for directory in [OUT, *(p for p in OUT.rglob("*") if p.is_dir())]:
        (directory / "__init__.py").write_text("", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
