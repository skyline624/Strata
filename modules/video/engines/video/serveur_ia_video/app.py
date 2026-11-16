"""Entry point: `python -m serveur_ia_video --family h3|ltx --socket S [--engine-id ID --profile P]`.

The brain launches it from engine.yaml with CUDA_VISIBLE_DEVICES, SERVEURIA_MODELS_JSON and SERVEURIA_MODELS_DIR set.
The gRPC server answers Health at once (STARTING); the models are checked and warmed on a thread, then READY."""

from __future__ import annotations

import argparse
import logging
import os
import threading
from collections.abc import Sequence

from serveur_ia_engine import StateTracker, parse_args, serve, setup_logging
from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_engine.proto.video.v1 import video_pb2_grpc

from . import __version__
from .engine_base import VideoEngine
from .service import VideoService

log = logging.getLogger("serveur_ia_video")
CAPABILITIES = ("generate", "list_models")


def make_engine(family: str, paths: ModelPaths | None = None) -> VideoEngine:
    paths = paths or ModelPaths.from_env()
    if family == "h3":
        from .h3 import H3Engine

        return H3Engine(paths)
    if family == "ltx":
        from .ltx import LtxEngine

        return LtxEngine(paths)
    raise ValueError(f"unknown engine family {family!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--family", required=True, choices=("h3", "ltx"))
    own, rest = parser.parse_known_args(argv)
    args = parse_args(rest)
    setup_logging()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    state = StateTracker()
    service = VideoService(make_engine(own.family), state)
    threading.Thread(target=service.load, name="load", daemon=True).start()
    serve(args.socket, args.engine_id, "video", __version__, CAPABILITIES,
          register=lambda server: video_pb2_grpc.add_VideoServicer_to_server(service, server),
          state=state, max_workers=4)
    return 0
