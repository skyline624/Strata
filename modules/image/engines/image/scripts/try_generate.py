#!/usr/bin/env python3
"""Call a running image engine (image-qwen) over its Unix socket, without the brain.

    try_generate.py --socket /tmp/image.sock --prompt "a red fox in the snow" --output-dir out/ \\
        [--width 1024 --height 1024 --steps 0 --seed 1 --count 4 --strength 0.6 --reference out/a.png:edit] [--cancel-after 20]

Waits for READY (Engine.Health), then streams Image.Generate: progress lines, each image as it arrives, then the result as
JSON. Needs the serveur-ia-engine SDK in the Python environment (it carries the generated stubs)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import grpc
from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.image.v1 import image_pb2, image_pb2_grpc

STATES = {v: k.removeprefix("ENGINE_STATE_") for k, v in engine_pb2.EngineState.items()}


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


def build_request(args: argparse.Namespace) -> image_pb2.ImageRequest:
    request = image_pb2.ImageRequest(
        model=args.model, prompt=args.prompt, negative_prompt=args.negative_prompt, strength=args.strength,
        width=args.width, height=args.height, steps=args.steps, count=args.count, output_dir=args.output_dir)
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
    parser.add_argument("--output-dir", required=True, help="folder where the engine writes the PNGs (must exist)")
    parser.add_argument("--model", default="")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--strength", type=float, default=0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--reference", action="append", default=[], metavar="PATH[:ROLE]", help="role: edit | subject | style")
    parser.add_argument("--lora", action="append", default=[], metavar="PATH[:WEIGHT]")
    parser.add_argument("--wait", type=float, default=900, help="seconds to wait for READY")
    parser.add_argument("--cancel-after", type=float, help="cancel the call after this many seconds")
    args = parser.parse_args()

    with grpc.insecure_channel(f"unix:{args.socket}") as channel:
        wait_ready(channel, args.wait)
        call = image_pb2_grpc.ImageStub(channel).Generate(build_request(args))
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
                elif kind == "image":
                    i = event.image
                    print(f"{now()} IMAGE {i.path} {i.width}x{i.height} seed={i.seed}", flush=True)
                elif kind == "result":
                    result = event.result
        except grpc.RpcError as error:
            print(f"{now()} {error.code().name}: {error.details()}", flush=True)
            return 2 if error.code() != grpc.StatusCode.CANCELLED else 3
        if result is None:
            print("no result", flush=True)
            return 1
        out = {"wall_s": round(time.monotonic() - started, 1), "first_progress_s": {k: round(v, 1) for k, v in stage_at.items()},
               "images": [{"path": i.path, "width": i.width, "height": i.height, "seed": i.seed} for i in result.images],
               "metrics": json.loads(result.metrics_json or "{}")}
        print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
