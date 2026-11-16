#!/usr/bin/env python3
"""Call a running music engine (music-yue2) over its Unix socket, without the brain.

    try_generate.py --socket /tmp/music.sock song --style "indie pop, female vocal, 96 bpm" --lyrics-file lyrics.txt \
        --output out/song.wav [--cot full|melody|off --abc-file score.abc --steps 0 --cfg 1.0 --seed 1] [--cancel-after 20]
    try_generate.py --socket /tmp/music.sock score --style "..." --lyrics-file lyrics.txt [--cot melody --seed 1]

Waits for READY (Engine.Health), then streams Music.GenerateSong / GenerateScore: progress lines (stages abc, tokens, synthesis,
decode), then the result as JSON. Needs the serveur-ia-engine SDK in the Python environment (it carries the generated stubs)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import grpc
from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.music.v1 import music_pb2, music_pb2_grpc

STATES = {v: k.removeprefix("ENGINE_STATE_") for k, v in engine_pb2.EngineState.items()}
COTS = {"": music_pb2.CHAIN_OF_THOUGHT_UNSPECIFIED, "full": music_pb2.CHAIN_OF_THOUGHT_FULL,
        "melody": music_pb2.CHAIN_OF_THOUGHT_MELODY, "off": music_pb2.CHAIN_OF_THOUGHT_OFF}


def wait_ready(channel: grpc.Channel, timeout: float) -> None:
    health = engine_pb2_grpc.EngineStub(channel).Health
    started = time.monotonic()
    deadline, last = started + timeout, None
    while True:
        try:
            report = health(engine_pb2.HealthRequest(), timeout=5)
            line = f"{STATES.get(report.state, report.state)} {report.message}".strip()
            if line != last:
                print(f"[health +{time.monotonic() - started:.0f}s] {line}", flush=True)
                last = line
            if report.state == engine_pb2.ENGINE_STATE_READY:
                return
            if report.state == engine_pb2.ENGINE_STATE_FAILED:
                sys.exit(f"engine failed to start: {report.message}")
        except grpc.RpcError as error:  # socket not there yet
            if last != "unreachable":
                print(f"[health] unreachable ({error.code().name})", flush=True)
                last = "unreachable"
        if time.monotonic() > deadline:
            sys.exit(f"not READY after {timeout:.0f} s")
        time.sleep(2)


def lyrics_of(args: argparse.Namespace) -> str:
    return Path(args.lyrics_file).read_text(encoding="utf-8") if args.lyrics_file else args.lyrics


def build_song(args: argparse.Namespace) -> music_pb2.SongRequest:
    request = music_pb2.SongRequest(
        model=args.model, lyrics=lyrics_of(args), style=args.style, chain_of_thought=COTS[args.cot], steps=args.steps,
        abc_score=Path(args.abc_file).read_text(encoding="utf-8") if args.abc_file else "", output_path=args.output)
    if args.cfg is not None:
        request.cfg = args.cfg
    if args.seed is not None:
        request.seed = args.seed
    return request


def build_score(args: argparse.Namespace) -> music_pb2.ScoreRequest:
    request = music_pb2.ScoreRequest(model=args.model, lyrics=lyrics_of(args), style=args.style, chain_of_thought=COTS[args.cot])
    if args.seed is not None:
        request.seed = args.seed
    return request


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--wait", type=float, default=900, help="seconds to wait for READY")
    parser.add_argument("--cancel-after", type=float, help="cancel the call after this many seconds")
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("song", "score"):
        one = sub.add_parser(name)
        one.add_argument("--style", required=True)
        group = one.add_mutually_exclusive_group(required=True)
        group.add_argument("--lyrics", default="")
        group.add_argument("--lyrics-file")
        one.add_argument("--model", default="")
        one.add_argument("--cot", choices=list(COTS), default="")
        one.add_argument("--seed", type=int)
        if name == "song":
            one.add_argument("--output", required=True, help="WAV to write (its folder must exist)")
            one.add_argument("--abc-file")
            one.add_argument("--steps", type=int, default=0)
            one.add_argument("--cfg", type=float)
    args = parser.parse_args()

    with grpc.insecure_channel(f"unix:{args.socket}") as channel:
        wait_ready(channel, args.wait)
        stub = music_pb2_grpc.MusicStub(channel)
        call = stub.GenerateSong(build_song(args)) if args.task == "song" else stub.GenerateScore(build_score(args))
        if args.cancel_after is not None:
            threading.Timer(args.cancel_after, lambda: (print("[cancel] cancelling the call", flush=True), call.cancel())).start()
        started, result, stage_at = time.monotonic(), None, {}

        def now() -> str:
            return f"[{time.monotonic() - started:7.1f}s]"

        try:
            for event in call:
                kind = event.WhichOneof("event")
                if kind == "progress":
                    p = event.progress
                    stage_at.setdefault(p.stage, time.monotonic() - started)
                    print(f"{now()} {p.stage} {p.done:g}/{p.total:g}", flush=True)
                elif kind == "result":
                    result = event.result
        except grpc.RpcError as error:
            print(f"{now()} {error.code().name}: {error.details()}", flush=True)
            return 2 if error.code() != grpc.StatusCode.CANCELLED else 3
        if result is None:
            print("no result", flush=True)
            return 1
        out = {"wall_s": round(time.monotonic() - started, 1), "first_progress_s": {k: round(v, 1) for k, v in stage_at.items()},
               "seed": result.seed, "abc_score": result.abc_score, "metrics": json.loads(result.metrics_json or "{}")}
        if args.task == "song":
            out.update(output_path=result.output_path, duration_seconds=result.duration_seconds)
        print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
