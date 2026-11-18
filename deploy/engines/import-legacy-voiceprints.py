"""Import compatible legacy pyannote prints into existing consenting Studio people."""

import argparse
import json
import math
import sqlite3
import struct
import unicodedata
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

MODEL = "pyannote/speaker-diarization-community-1|pyannote4-centroids-v1"


def name_key(name):
    return unicodedata.normalize("NFKC", name).strip().casefold()


def timestamp(seconds):
    return datetime.fromtimestamp(seconds, UTC).isoformat(" ")


def migrate(legacy, studio, account, apply):
    admin = studio.execute("SELECT Id FROM Accounts WHERE Id = ? COLLATE NOCASE AND Role = 'Admin'", (account,)).fetchone()
    if admin is None:
        raise ValueError("The destination must be an existing Studio admin account.")
    account = admin[0]
    people = {
        name_key(name): person
        for person, name in studio.execute("SELECT Id, Name FROM AudioPersons WHERE AccountId = ?", (account,))
    }
    rows = []
    for transcription, label, name, vector_json, created in legacy.execute(
        "SELECT s.transcription_id,s.label,p.name,s.vector,s.created "
        "FROM samples s JOIN persons p ON p.id=s.person_id WHERE s.model=? AND p.auto=0", (MODEL,),
    ):
        person = people.get(name_key(name))
        if person is None:
            continue
        vector = json.loads(vector_json)
        if len(vector) != 256 or not all(map(math.isfinite, vector)) or not any(vector):
            raise ValueError("Invalid legacy voice vector.")
        consent = studio.execute(
            "SELECT MIN(ConsentAt) FROM AudioVoicePrints WHERE AccountId=? AND PersonId=?", (account, person),
        ).fetchone()[0]
        if consent is None:
            raise ValueError("A destination person lacks an existing Studio consent attestation.")
        row_id = str(uuid5(NAMESPACE_URL, f"serveur-ia/{account}/{transcription}/{label}")).upper()
        # The legacy registry required at least three seconds but did not retain sample duration.
        rows.append((row_id, person, account, struct.pack("<256f", *vector), MODEL, 3.0,
                     f"legacy-pyannote:{transcription}:{label}", consent, timestamp(created)))

    added = 0
    if apply:
        studio.execute("BEGIN IMMEDIATE")
        for row in rows:
            added += studio.execute(
                "INSERT INTO AudioVoicePrints (Id,PersonId,AccountId,Vector,ModelId,SpeechSeconds,Source,ConsentAt,CreatedAt) "
                "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(Id) DO NOTHING", row,
            ).rowcount
        studio.commit()
    return len({row[1] for row in rows}), len(rows), added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("studio", type=Path)
    parser.add_argument("--account", required=True, type=UUID)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.legacy.resolve().as_uri() + "?mode=ro", uri=True)) as old, closing(
        sqlite3.connect(args.studio.resolve().as_uri() + ("?mode=rw" if args.apply else "?mode=ro"), uri=True)
    ) as new:
        people, eligible, added = migrate(old, new, str(args.account), args.apply)
    print(f"people={people} eligible={eligible} inserted={added}")


if __name__ == "__main__":
    main()
