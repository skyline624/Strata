"""Stage the pinned listening and TRELLIS assets without changing the installed engine registry."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import tomllib
from pathlib import Path


def stage(source, destination, catalogs):
    destination.mkdir(parents=True, exist_ok=True)
    result = {}
    for catalog in catalogs:
        with catalog.open("rb") as stream:
            files = tomllib.load(stream)["fichiers"]
        for role, spec in files.items():
            relative = Path(spec["repertoire"]) / spec["nom"]
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(relative)
            src = (source / relative).resolve(strict=True)
            dst = destination / relative
            if not src.is_relative_to(source) or dst.is_symlink() or not dst.resolve().is_relative_to(destination):
                raise ValueError(relative)
            size = spec["octets"]
            if src.stat().st_size != size:
                raise ValueError(f"Incorrect size: {relative}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                if src.suffix in {".safetensors", ".ckpt", ".pt", ".pth", ".pb", ".th", ".onnx"} and src.stat().st_dev == dst.parent.stat().st_dev:
                    os.link(src, dst)
                else:
                    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                        copied = Path(tmp) / "asset"
                        shutil.copyfile(src, copied)
                        os.replace(copied, dst)
            digest = hashlib.sha256()
            expected = spec["empreinte"]
            git = hashlib.sha1(f"blob {size}\0".encode()) if len(expected) == 40 else None
            with dst.open("rb") as stream:
                while block := stream.read(4 * 1024 * 1024):
                    digest.update(block)
                    if git is not None:
                        git.update(block)
            if dst.stat().st_size != size or (git or digest).hexdigest() != expected:
                raise ValueError(f"Incorrect content: {relative}")
            if not src.samefile(dst):
                with src.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest.hexdigest():
                        raise ValueError(f"Configuration differs from source: {relative}")
            result[str(relative)] = {"catalog": catalog.stem, "role": role, "bytes": size, "sha256": digest.hexdigest()}
        print(f"{catalog.stem}: {len(files)} files verified", flush=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=destination, delete=False) as tmp:
        json.dump(result, tmp, indent=2)
    os.replace(tmp.name, destination / "verified.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("catalog", type=Path, nargs="+")
    args = parser.parse_args()
    stage(args.source.resolve(strict=True), args.destination.resolve(), args.catalog)
