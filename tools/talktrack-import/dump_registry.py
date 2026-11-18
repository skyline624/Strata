#!/usr/bin/env python3
"""Reads the old speaker registry (read-only) and prints the mapping person -> (recording, speaker) as JSON.

Run it on the server, as root because the file is 0600, and keep the output OUT of git (it holds names):

  ssh serveur-ia 'sudo python3 -I -' < dump_registry.py > registry-mapping.json

The vectors are never read: pyannote 256-d vectors cannot be used by the ERes2Net engine. `aliases` only maps the id
of a merged person to the id that absorbed it (the old registry did not keep the merged name).
"""

import json
import sqlite3
import sys

PATH = sys.argv[1] if len(sys.argv) > 1 else "/mnt/donnees/audio/speakers/speakers.sqlite3"

db = sqlite3.connect(f"file:{PATH}?mode=ro&immutable=1", uri=True)
persons = {pid: {"name": name} for pid, name in db.execute("select id, name from persons")}
samples = [
    {"transcription_id": t, "label": label, "person_id": pid}
    for t, label, pid in db.execute("select transcription_id, label, person_id from samples order by created")
]
aliases = [{"old_id": o, "new_id": n} for o, n in db.execute("select old_id, new_id from aliases")]
print(json.dumps({"persons": persons, "samples": samples, "aliases": aliases}, ensure_ascii=False))
