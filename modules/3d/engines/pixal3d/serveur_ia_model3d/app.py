"""Entry point: `python -m serveur_ia_model3d --socket S [--engine-id ID --profile P]`.

The brain launches it from engine.yaml with CUDA_VISIBLE_DEVICES (two cards) and the PIXAL3D_* paths of the manifest. The gRPC
server answers Health at once (STARTING); the pipelines load on a thread (minutes: about 40 GiB read), then READY."""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence

from serveur_ia_engine import StateTracker, parse_args, serve, setup_logging
from serveur_ia_engine.proto.model3d.v1 import model3d_pb2_grpc

from . import __version__
from .engine import Config, Pixal3DResident
from .service import Model3dService

CAPABILITIES = ("generate",)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    state = StateTracker()
    service = Model3dService(Pixal3DResident(Config.from_env(os.environ)), state)
    threading.Thread(target=service.load, name="load", daemon=True).start()
    serve(args.socket, args.engine_id, "3d", __version__, CAPABILITIES,
          register=lambda server: model3d_pb2_grpc.add_Model3dServicer_to_server(service, server),
          state=state, max_workers=4)
    return 0
