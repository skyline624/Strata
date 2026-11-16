"""Entry point: `python -m serveur_ia_image --socket S [--engine-id ID --profile P]`.

The brain launches it from engine.yaml with CUDA_VISIBLE_DEVICES, SERVEURIA_MODELS_JSON and SERVEURIA_MODELS_DIR set.
The gRPC server answers Health at once (STARTING); the models are checked and warmed on a thread, then READY."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence

from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_engine import StateTracker, parse_args, serve, setup_logging
from serveur_ia_engine.proto.image.v1 import image_pb2_grpc

from . import __version__
from .engine_base import ImageEngine
from .service import ImageService

CAPABILITIES = ("generate", "list_models")


def make_engine(paths: ModelPaths | None = None) -> ImageEngine:
    from .qwen import QwenImageEngine

    return QwenImageEngine(paths or ModelPaths.from_env())


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    state = StateTracker()
    service = ImageService(make_engine(), state)
    threading.Thread(target=service.load, name="load", daemon=True).start()
    serve(args.socket, args.engine_id, "image", __version__, CAPABILITIES,
          register=lambda server: image_pb2_grpc.add_ImageServicer_to_server(service, server),
          state=state, max_workers=4)
    return 0
