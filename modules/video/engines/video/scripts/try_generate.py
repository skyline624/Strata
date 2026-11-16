#!/usr/bin/env python3
"""Call a running video engine (video-h3 / video-ltx) over its Unix socket, without the brain.

    try_generate.py --socket /tmp/h3.sock --prompt "a red fox in the snow" --output out/fox.mp4 \\
        --width 768 --height 432 --frames 22 --turbo --steps 6 [--cancel-after 20] [--continue-from prev.mp4]

Waits for READY (Engine.Health), then streams Video.Generate: progress lines, then the result as JSON.
Needs the serveur-ia-engine SDK in the Python environment (it carries the generated stubs)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import grpc
from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.video.v1 import video_pb2, video_pb2_grpc

STATES = {v: k.removeprefix("ENGINE_STATE_") for k, v in engine_pb2.EngineState.items()}


def wait_ready(channel: grpc.Channel, timeout: float) -> None:
    health = engine_pb2_grpc.EngineStub(channel).Health
    deadline, last = time.monotonic() + timeout, None
    while True:
        try:
            report = health(engine_pb2.HealthRequest(), timeout=5)
            line = f"{STATES.get(report.state, report.state)} {report.message}".strip()
            if line != last:
                print(f"[health] {line}", flush=True)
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


def build_request(args: argparse.Namespace) -> video_pb2.VideoRequest:
    request = video_pb2.VideoRequest(
        model=args.model, prompt=args.prompt, negative_prompt=args.negative_prompt, width=args.width,
        height=args.height, frames=args.frames, steps=args.steps, turbo=args.turbo, output_path=args.output,
        first_frame_path=args.first_frame, last_frame_path=args.last_frame, audio_path=args.audio,
        continue_from_path=args.continue_from)
    if args.seed is not None:
        request.seed = args.seed
    if args.guidance is not None:
        request.guidance = args.guidance
    for item in args.reference:
        path, _, role = item.partition(":")
        request.references.add(path=path, role=role)
    for item in args.lora:
        path, _, weight = item.partition(":")
        request.loras.add(path=path, weight=float(weight or 1))
    return request


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True, help="MP4 written by the engine (its folder must exist)")
    parser.add_argument("--model", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--turbo", action="store_true")
    parser.add_argument("--first-frame", default="")
    parser.add_argument("--last-frame", default="")
    parser.add_argument("--audio", default="")
    parser.add_argument("--continue-from", default="")
    parser.add_argument("--reference", action="append", default=[], metavar="PATH[:ROLE]")
    parser.add_argument("--lora", action="append", default=[], metavar="PATH[:WEIGHT]")
    parser.add_argument("--wait", type=float, default=1500, help="seconds to wait for READY")
    parser.add_argument("--cancel-after", type=float, help="cancel the call after this many seconds")
    args = parser.parse_args()

    with grpc.insecure_channel(f"unix:{args.socket}") as channel:
        wait_ready(channel, args.wait)
        call = video_pb2_grpc.VideoStub(channel).Generate(build_request(args))
        if args.cancel_after is not None:
            threading.Timer(args.cancel_after, lambda: (print("[cancel] cancelling the call", flush=True), call.cancel())).start()
        started, result = time.monotonic(), None
        try:
            for event in call:
                if event.HasField("progress"):
                    p = event.progress
                    print(f"[{time.monotonic() - started:7.1f}s] {p.stage} {p.done:g}/{p.total:g}", flush=True)
                else:
                    result = event.result
        except grpc.RpcError as error:
            print(f"[{time.monotonic() - started:7.1f}s] {error.code().name}: {error.details()}", flush=True)
            return 2 if error.code() != grpc.StatusCode.CANCELLED else 3
        if result is None:
            print("no result", flush=True)
            return 1
        out = {"wall_s": round(time.monotonic() - started, 1), "output_path": result.output_path,
               "width": result.width, "height": result.height, "frames": result.frames, "fps": result.fps,
               "seed": result.seed, "duration_seconds": result.duration_seconds,
               "metrics": json.loads(result.metrics_json or "{}")}
        print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
