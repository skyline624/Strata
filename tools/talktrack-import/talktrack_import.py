#!/usr/bin/env python3
"""Recompute voice prints of the old speaker registry in serveur-ia, from the TalkTrack recordings.

Runs on the owner's PC (Python 3.9+, ffmpeg on the PATH, standard library only). Nothing here prints a person name,
a transcript text or a vector: output is counts, positions in the mapping and statuses. See docs/guide/voice-import.md.

  plan      cut the clips and show what would be sent; no network
  import    cut the clips and POST them to the brain: a dry run, or the real import with --apply
  validate  leave-one-out recognition over the account's prints (accuracy only)
  rollback  delete the prints whose Source starts with a prefix

The mapping file comes from dump_registry.py (old person -> recording/speaker). Keep it out of git.
"""

import argparse
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

DEFAULT_RECORDINGS = r"E:\Développement\TalkTrack\recordings"
DEFAULT_STATEMENT = (
    "I attest that each person recorded in these clips agreed that their voice be kept to recognise them in "
    "my recordings, and that I may import these voice prints."
)
OVERLAP_LIMIT = 0.2  # seconds of cross-talk tolerated in a "clean" turn
EDGE = 0.1  # trimmed at both ends of a turn: ASR boundaries are loose


def select_turns(segments, label, cap=120.0, min_turn=2.0):
    """Longest clean turns of `label` (little overlap with other speakers), at most `cap` seconds, in time order.

    Falls back to overlapped turns when the clean ones are fewer than `min_turn` in total.
    Returns (list of (start, end), clean: bool).
    """
    mine = [(s["start"], s["end"]) for s in segments if s.get("speaker") == label and s["end"] - s["start"] >= min_turn]
    others = [(s["start"], s["end"]) for s in segments if s.get("speaker") != label]

    def overlap(a):
        return sum(max(0.0, min(a[1], b[1]) - max(a[0], b[0])) for b in others if b[0] < a[1] and b[1] > a[0])

    clean = [t for t in mine if overlap(t) <= OVERLAP_LIMIT]
    pool, is_clean = (clean, True) if sum(e - s for s, e in clean) >= min_turn else (mine, False)
    chosen, total = [], 0.0
    for start, end in sorted(pool, key=lambda t: t[0] - t[1]):  # longest first
        length = end - start - 2 * EDGE
        if length > 0 and total + length <= cap:
            chosen.append((start + EDGE, end - EDGE))
            total += length
    return sorted(chosen), is_clean


def cut_clip(audio, turns, out_path):
    """Concatenates the turns of `audio` into a mono 16 kHz s16 WAV."""
    parts = [f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]" for i, (s, e) in enumerate(turns)]
    chain = "".join(f"[a{i}]" for i in range(len(turns)))
    graph = ";".join(parts) + f";{chain}concat=n={len(turns)}:v=0:a=1,aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono[out]"
    # inline graph: at most ~60 turns (cap / min turn), far below the command line limits
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", audio, "-filter_complex", graph, "-map", "[out]", "-ar", "16000", "-ac", "1", out_path]
    subprocess.run(cmd, check=True)


def build_plan(mapping, recordings, workdir, cap, audio_name, log):
    """Cuts every mapped clip. Returns a list of persons: {"id", "clips": [{"source", "path", "seconds", "clean"}]}."""
    persons = {}
    transcripts = {}
    for sample in mapping["samples"]:
        tid = sample["transcription_id"]  # talktrack:recording_YYYYMMDD_HHMMSS
        recording = tid.split(":", 1)[1]
        folder = os.path.join(recordings, recording)
        if recording not in transcripts:
            path = os.path.join(folder, "transcript.json")
            transcripts[recording] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
        transcript = transcripts[recording]
        audio = os.path.join(folder, audio_name)
        if transcript is None or not os.path.exists(audio):
            log(f"skip {recording}/{sample['label']}: transcript or audio not found")
            continue
        turns, clean = select_turns(transcript["segments"], sample["label"], cap)
        if not turns:
            log(f"skip {recording}/{sample['label']}: no usable turn")
            continue
        out = os.path.join(workdir, f"{uuid.uuid4().hex}.wav")
        cut_clip(audio, turns, out)
        seconds = sum(e - s for s, e in turns)
        persons.setdefault(sample["person_id"], {"id": sample["person_id"], "clips": []})["clips"].append(
            {"source": f"{tid}:{sample['label']}", "path": out, "seconds": round(seconds, 1), "clean": clean}
        )
    return list(persons.values())


def manifest_for(person, mapping, account, consent, create_new):
    name = mapping["persons"][person["id"]]["name"]
    aliases = [a for a in mapping["persons"][person["id"]].get("aliases", [])]
    return {
        "account": account,
        "createNew": create_new,
        "consent": consent,
        "persons": [{
            "name": name,
            "aliases": aliases,
            "clips": [{"file": f"clip{i}", "source": c["source"]} for i, c in enumerate(person["clips"])],
        }],
    }


def multipart(manifest, clips):
    boundary = uuid.uuid4().hex
    body = bytearray()

    def part(headers, data):
        body.extend(f"--{boundary}\r\n{headers}\r\n\r\n".encode())
        body.extend(data)
        body.extend(b"\r\n")

    part('Content-Disposition: form-data; name="manifest"', json.dumps(manifest).encode("utf-8"))
    for i, clip in enumerate(clips):
        with open(clip["path"], "rb") as f:
            part(f'Content-Disposition: form-data; name="clip{i}"; filename="clip{i}.wav"\r\nContent-Type: audio/wav', f.read())
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def call(args, method, path, query, body=None, content_type=None):
    url = args.url.rstrip("/") + path + ("?" + urllib.parse.urlencode(query) if query else "")
    request = urllib.request.Request(url, data=body, method=method)
    request.add_header("Authorization", f"Bearer {args.key}")
    if content_type:
        request.add_header("Content-Type", content_type)
    context = ssl.create_default_context(cafile=args.cafile) if args.cafile else ssl.create_default_context()
    if args.insecure:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(request, context=context, timeout=1800) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = json.load(error).get("title", "")
        except Exception:  # noqa: BLE001 - the body is only a hint
            pass
        sys.exit(f"HTTP {error.code} {detail}")


def consent_from(args):
    return {
        "attestedBy": args.attested_by,
        "attestedAt": args.attested_at or datetime.now(timezone.utc).isoformat(),
        "statement": args.statement,
    }


def run_plan(args, upload):
    mapping = json.load(open(args.mapping, encoding="utf-8"))
    log = lambda m: print(m, file=sys.stderr)  # noqa: E731
    workdir = tempfile.mkdtemp(prefix="talktrack-import-")
    try:
        persons = build_plan(mapping, args.recordings, workdir, args.max_seconds, args.audio, log)
        totals = {"persons": len(persons), "clips": 0, "seconds": 0.0, "added": 0, "rejected": 0, "existing": 0, "evicted": 0, "created": 0, "merged": 0}
        for n, person in enumerate(persons, 1):
            clips = person["clips"]
            totals["clips"] += len(clips)
            totals["seconds"] += sum(c["seconds"] for c in clips)
            line = f"person {n}/{len(persons)}: {len(clips)} clip(s), {sum(c['seconds'] for c in clips):.0f} s"
            if upload:
                report = call(args, "POST", "/api/audio/persons/import", {"apply": "true" if args.apply else "false"},
                              *multipart(manifest_for(person, mapping, args.account, consent_from(args), args.create_new), clips))
                for key, field in (("created", "personsCreated"), ("merged", "personsMerged"), ("added", "printsAdded"),
                                   ("rejected", "printsRejected"), ("existing", "printsExisting"), ("evicted", "printsEvicted")):
                    totals[key] += report[field]
                result = report["persons"][0]
                statuses = ",".join(c["status"] for c in result["clips"])
                line += f" -> {result['action']}; clips: {statuses}"
            print(line)
        print(("APPLIED " if upload and args.apply else "DRY RUN " if upload else "PLAN ") + json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in totals.items()}))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["plan", "import", "validate", "rollback"])
    parser.add_argument("--mapping", help="JSON written by dump_registry.py")
    parser.add_argument("--recordings", default=DEFAULT_RECORDINGS)
    parser.add_argument("--audio", default="combined_audio.mp3", help="audio file of a recording that the transcript timestamps refer to")
    parser.add_argument("--max-seconds", type=float, default=120.0, help="speech kept per print")
    parser.add_argument("--url", default=os.environ.get("SERVEURIA_URL", "https://localhost:8443"))
    parser.add_argument("--key", default=os.environ.get("SERVEURIA_KEY"), help="API key with the audio and admin scopes (or SERVEURIA_KEY)")
    parser.add_argument("--insecure", action="store_true", help="do not verify the TLS certificate (self-signed)")
    parser.add_argument("--cafile", help="PEM certificate of the server (data/tls/cert.pem)")
    parser.add_argument("--account", help="GUID of the account that receives the prints (required, no default)")
    parser.add_argument("--apply", action="store_true", help="really import (import) / really delete (rollback); default is a dry run")
    parser.add_argument("--create-new", action="store_true", help="never merge into an existing person of the same name")
    parser.add_argument("--attested-by")
    parser.add_argument("--attested-at", help="ISO date of the attestation, default now")
    parser.add_argument("--statement", default=DEFAULT_STATEMENT)
    parser.add_argument("--prefix", default="talktrack:", help="rollback: Source prefix")
    parser.add_argument("--delete-empty-persons", action="store_true", help="rollback: also delete the persons left without any print")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--margin", type=float)
    args = parser.parse_args()

    if args.command == "plan":
        if not args.mapping:
            parser.error("--mapping is required")
        return run_plan(args, upload=False)
    if not args.key:
        parser.error("--key (or SERVEURIA_KEY) is required")
    if not args.account:
        parser.error("--account is required: name the account that receives the prints")
    if args.command == "import":
        if not args.mapping or not args.attested_by:
            parser.error("--mapping and --attested-by are required")
        return run_plan(args, upload=True)
    if args.command == "validate":
        query = {"account": args.account, **({"threshold": args.threshold} if args.threshold is not None else {}),
                 **({"margin": args.margin} if args.margin is not None else {})}
        report = call(args, "GET", "/api/audio/persons/import/validation", query)
        print(json.dumps(report, indent=2))
        return None
    # rollback
    if not args.apply:
        sys.exit("rollback deletes data: add --apply to confirm")
    query = {"account": args.account, "sourcePrefix": args.prefix, "deleteEmptyPersons": str(args.delete_empty_persons).lower()}
    print(json.dumps(call(args, "DELETE", "/api/audio/persons/import", query)))
    return None


if __name__ == "__main__":
    main()
