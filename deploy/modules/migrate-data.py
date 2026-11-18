"""With Studio and both stores stopped, adopt their existing Docker volumes into native module storage."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").digest()


def inventory(root):
    result = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected volume entry: {path}")
        result[path.relative_to(root)] = digest(path) if path.is_file() else None
    return result


def adopt(engine, volume, destination, uid):
    if subprocess.check_output(
        ["docker", "ps", "--filter", "volume=" + volume, "-q"]
    ).strip():
        raise RuntimeError(f"{volume} still has a running writer")
    info = json.loads(subprocess.check_output(["docker", "volume", "inspect", volume]))[
        0
    ]
    if info["Name"] != volume or info["Driver"] != "local":
        raise ValueError("Expected the named local Docker volume")
    source = Path(info["Mountpoint"])
    contents = inventory(source)
    if destination.exists() and any(destination.iterdir()):
        if inventory(destination) != contents:
            raise RuntimeError(
                f"Native {engine} state already exists and differs; both copies have been preserved"
            )
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "verified"
        shutil.copytree(source, stage, symlinks=True)
        if inventory(stage) != contents:
            raise RuntimeError(f"Verification failed for {engine}")
        for p in [stage, *stage.rglob("*")]:
            os.chown(p, uid, 1000)
        os.replace(stage, destination)
    print(f"{engine}: verified {len(contents)} files and directories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--project", default="serveur-ia")
    args = parser.parse_args()
    root = args.home.resolve(strict=True) / "module-runtimes"
    for name in ("serveur-ia", "qdrant", "spiderfoot"):
        if subprocess.check_output(
            [
                "docker",
                "ps",
                "-q",
                "--filter",
                "label=com.docker.compose.project=" + args.project,
                "--filter",
                "label=com.docker.compose.service=" + name,
            ]
        ).strip():
            raise RuntimeError(f"Stop {name} before migrating its data")
    for engine in ("qdrant", "spiderfoot"):
        if subprocess.check_output(
            [
                "systemctl",
                "list-units",
                "--state=running,activating",
                "--no-legend",
                "serveur-ia-module-" + engine + "@*.service",
            ]
        ).strip():
            raise RuntimeError(f"Stop the native {engine} before copying")
    for engine, name in [("qdrant", "osint-index"), ("spiderfoot", "spiderfoot-data")]:
        state = root / "state" / engine
        adopt(
            engine,
            args.project + "_" + name,
            state / "storage" if engine == "qdrant" else state,
            state.stat().st_uid,
        )
    (root / ".migrated").touch()
