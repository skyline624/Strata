"""Exercise the model-registry migration in a private snapshot of the new Studio."""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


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
            print(snapshot, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    os.umask(0o077)
    rehearse(parser.parse_args().production.resolve(strict=True))
