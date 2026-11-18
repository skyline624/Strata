"""Activate a rehearsed model layout on the production Compose service, with rollback."""
import argparse
import os
import runpy
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path


def replace_file(src, dst):
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        candidate = Path(tmp) / "replacement"
        shutil.copy2(src, candidate, follow_symlinks=False)
        os.replace(candidate, dst)


def activate(root):
    compose = root / "repo/deploy"
    dbpath = root / "data/serveur-ia.db"
    def docker(*args):
        return subprocess.check_output(["docker", *args], cwd=compose, text=True).strip()

    def idle():
        with sqlite3.connect(dbpath.as_uri() + "?mode=ro", uri=True) as db:
            if db.execute("SELECT 1 FROM Tasks WHERE State IN ('Running','Queued') LIMIT 1").fetchone():
                raise RuntimeError("The production task queue is active")
            if db.execute("SELECT 1 FROM Models WHERE State IN ('Downloading','Verifying') LIMIT 1").fetchone():
                raise RuntimeError("An installation is active")

    def start():
        docker("compose", "up", "-d", "--no-build", "--pull", "never", "--no-deps", "serveur-ia")
        container = docker("compose", "ps", "-q", "serveur-ia")
        for _ in range(90):
            if docker("inspect", "--format", "{{.State.Health.Status}}", container) == "healthy":
                return container
            time.sleep(2)
        raise RuntimeError("Production failed its health check")

    idle()
    docker("compose", "stop", "serveur-ia")
    changed = []
    records = []
    migrated = False
    try:
        idle()
        snapshot = runpy.run_path(str(Path(__file__).with_name("rehearse-model-paths.py")))["rehearse"](root)
        with sqlite3.connect(dbpath) as db:
            db.execute("ATTACH DATABASE ? AS candidate", (str(snapshot / "candidate.db"),))
            for table in ("Models", "Loras"):
                records.extend((table, *row) for row in db.execute(
                    f"SELECT a.Id,a.Path,b.Path FROM main.{table} a JOIN candidate.{table} b ON a.Id=b.Id WHERE a.Path<>b.Path"))
            for table, ident, old, new in records:
                if db.execute(f"UPDATE {table} SET Path=? WHERE Id=? AND Path=?", (new, ident, old)).rowcount != 1:
                    raise RuntimeError("The live registry changed after rehearsal")
        migrated = True
        for folder, dirs, files in os.walk(snapshot / "after"):
            for name in files + [d for d in dirs if Path(folder, d).is_symlink()]:
                src = Path(folder, name)
                rel = src.relative_to(snapshot / "after")
                replace_file(src, root / rel)
                changed.append(rel)
        docker("compose", "config", "--quiet")
        container = start()
        import json
        mounts = {entry["Destination"] for entry in json.loads(docker("inspect", "--format", "{{json .Mounts}}", container))}
        if mounts.intersection({"/studio", "/weights/maya", "/weights/strata"}):
            raise RuntimeError("A legacy mount is still active")
        for _, _, _, new in records:
            docker("exec", container, "test", "-r", new)
        print(f"Activated {len(records)} registry paths and {len(changed)} filesystem changes. Backup: {snapshot}")
    except BaseException:
        docker("compose", "stop", "serveur-ia")
        for rel in reversed(changed):
            replace_file(snapshot / "before" / rel, root / rel)
        if migrated:
            with sqlite3.connect(dbpath) as db:
                for table, ident, old, new in records:
                    db.execute(f"UPDATE {table} SET Path=? WHERE Id=? AND Path=?", (old, ident, new))
        start()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    os.umask(0o077)
    activate(parser.parse_args().production.resolve(strict=True))
