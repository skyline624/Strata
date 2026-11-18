"""Exercise the model-registry migration in a private snapshot of the new Studio."""
import argparse
import json
import os
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def prepare_layout(root, snapshot, manifest):
    prefixes = ("/studio/", "/weights/maya/", "/weights/strata/")
    prefix = "/import/studio-autonome"
    changes = []

    def relocated(old):
        new = prefix + old
        asset = root / new[1:]
        if not asset.exists() or (not asset.is_dir() and old not in manifest):
            raise ValueError(f"Unverified reference: {old}")
        return new

    for area in ("data", "models"):
        for folder, dirs, files in os.walk(root / area):
            for name in dirs + files:
                link = Path(folder, name)
                if not link.is_symlink():
                    continue
                old = os.readlink(link)
                if old.startswith(prefixes):
                    changes.append((link, old, relocated(old)))

    def rewrite(obj):
        if isinstance(obj, dict):
            return {rewrite(key): rewrite(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [rewrite(value) for value in obj]
        if isinstance(obj, str) and obj.startswith(prefixes):
            path, sep, rest = obj.partition("|")
            return relocated(path) + sep + rest
        return obj

    for folder in ("data/config", "data/run"):
        for file in (root / folder).glob("*.json"):
            content = file.read_text()
            if not any(p in content for p in prefixes):
                continue
            document = json.loads(content)
            replacement = rewrite(document)
            if document != replacement:
                changes.append((file, None, json.dumps(replacement, ensure_ascii=False, indent=2)))

    overlay = root / "compose.prod.yaml"
    content = overlay.read_text()
    for mount in ("/mnt/donnees/studio/modeles:/studio:ro", "/mnt/donnees/strata:/weights/strata:ro",
                  "/mnt/donnees/maya/models/Maya-S24:/weights/maya:ro"):
        content, count = re.subn(r"(?m)^\s*-[ \t]+" + re.escape(mount) + r"[ \t]*$", "", content)
        if count != 1:
            raise ValueError(f"Expected exactly one production mount for {mount}")
    changes.append((overlay, None, content))
    for file, link, replacement in changes:
        relative = file.relative_to(root)
        before, after = (snapshot / part / relative for part in ("before", "after"))
        before.parent.mkdir(parents=True, exist_ok=True)
        after.parent.mkdir(parents=True, exist_ok=True)
        if link is not None:
            before.symlink_to(link)
            after.symlink_to(replacement)
        else:
            shutil.copy2(file, before)
            after.write_text(replacement)
            shutil.copymode(file, after)
    return len(changes)


def rehearse(root):
    manifest = json.loads((root / "import/studio-autonome/verified.json").read_text())
    snapshot = root / "backups" / datetime.now(timezone.utc).strftime("model-rehearsal-%Y%m%dT%H%M%S%fZ")
    snapshot.mkdir(mode=0o700, parents=True)
    backup = snapshot / "serveur-ia.db"
    candidate = snapshot / "candidate.db"
    with closing(sqlite3.connect((root / "data/serveur-ia.db").as_uri() + "?mode=ro", uri=True)) as live:
        with closing(sqlite3.connect(backup)) as original, closing(sqlite3.connect(candidate)) as trial:
            live.backup(original)
            original.backup(trial)
            counts = {}
            with trial:
                for table in ("Models", "Loras"):
                    rows = trial.execute(f"SELECT Id,Path,Bytes,Sha256 FROM {table}").fetchall()
                    counts[table] = 0
                    for ident, old, size, checksum in rows:
                        if not old.startswith(("/studio/", "/weights/maya/", "/weights/strata/")):
                            continue
                        item = manifest[old]
                        new = item["path"]
                        if not new.startswith("/import/studio-autonome/"):
                            raise ValueError(new)
                        asset = (root / new[1:]).resolve(strict=True)
                        if (not asset.is_relative_to(root / "import/studio-autonome")
                                or asset.stat().st_size != size or item["sha256"] != checksum.lower()):
                            raise ValueError(old)
                        trial.execute(f"UPDATE {table} SET Path=? WHERE Id=?", (new, ident))
                        counts[table] += 1
                if trial.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or trial.execute("PRAGMA foreign_key_check").fetchone():
                    raise RuntimeError("Database integrity check failed")
            changes = prepare_layout(root, snapshot, manifest)
            print(snapshot, counts, f"{changes} filesystem changes prepared")
            return snapshot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    os.umask(0o077)
    rehearse(parser.parse_args().production.resolve(strict=True))
