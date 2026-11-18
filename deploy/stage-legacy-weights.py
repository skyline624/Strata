"""Stage registered legacy weights in the production tree without modifying the live registry."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

MOUNTS = {
    "/weights/maya/": Path("/mnt/donnees/maya/models/Maya-S24"),
    "/weights/strata/": Path("/mnt/donnees/strata"),
    "/studio/": Path("/mnt/donnees/studio/modeles"),
}


def linked_files(root):
    """Include tokenizer directories, MTP and engine packs reached outside the SQL registry."""
    for area in ("data", "models"):
        for folder, dirs, files in os.walk(root / area):
            for name in dirs + files:
                link = Path(folder, name)
                if not link.is_symlink():
                    continue
                target = os.readlink(link)
                for prefix, mount in MOUNTS.items():
                    if not target.startswith(prefix):
                        continue
                    src = (mount / target.removeprefix(prefix)).resolve(strict=True)
                    if not src.is_relative_to(mount.resolve()):
                        raise ValueError(link)
                    if src.is_dir():
                        for item in sorted(src.rglob("*")):
                            if item.is_symlink():
                                raise ValueError(f"Nested link requires inspection: {item}")
                            if item.is_file():
                                yield target + "/" + item.relative_to(src).as_posix()
                    else:
                        yield target


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(root):
    destination = root / "import" / "studio-autonome"
    destination.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect((root / "data/serveur-ia.db").as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT Path, Bytes, Sha256 FROM Models WHERE State='Ready' UNION SELECT Path, Bytes, Sha256 FROM Loras").fetchall()
    records = {}
    for path, size, digest in rows:
        if records.setdefault(path, (size, digest)) != (size, digest):
            raise ValueError(f"Conflicting registry entries: {path}")
    for path in linked_files(root):
        records.setdefault(path, (None, None))
    manifest = {}
    for original, (size, digest) in sorted(records.items()):
        for prefix, mount in MOUNTS.items():
            if original.startswith(prefix):
                break
        else:
            continue
        relative = Path(original.removeprefix(prefix))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(original)
        source = (mount / relative).resolve(strict=True)
        if not source.is_relative_to(mount.resolve()):
            raise ValueError(source)
        target = destination / prefix.strip("/") / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or not target.resolve().is_relative_to(destination.resolve()):
            raise ValueError(target)
        immutable = source.suffix in {".gguf", ".safetensors", ".bin"}
        if not target.exists():
            if immutable and source.stat().st_dev == target.parent.stat().st_dev:
                os.link(source, target)
            else:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                    with source.open("rb") as src:
                        shutil.copyfileobj(src, tmp)
                os.replace(tmp.name, target)
        actual = checksum(target)
        source_digest = actual if source.samefile(target) else checksum(source)
        if digest is None:
            digest = source_digest
            size = source.stat().st_size
        if (source_digest != actual or actual.lower() != digest.lower() or
                source.stat().st_size != size or target.stat().st_size != size):
            raise ValueError(f"Integrity check failed: {target}")
        manifest[original] = {"path": "/import/" + target.relative_to(root / "import").as_posix(), "sha256": actual, "bytes": size}
        print(f"{len(manifest)} verified", flush=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=destination, delete=False) as tmp:
        json.dump(manifest, tmp, indent=2)
    os.replace(tmp.name, destination / "verified.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    stage(parser.parse_args().production.resolve(strict=True))
