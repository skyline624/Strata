"""`Image` gRPC service: validation of the request and image events; the generic part is serveur_ia_diffsynth.service."""

from __future__ import annotations

import json
from pathlib import Path

import grpc
from serveur_ia_diffsynth.service import GenerationService
from serveur_ia_engine.proto.image.v1 import image_pb2, image_pb2_grpc

from .engine_base import GenerationOutput
from .plan import build_plan, check_files


class ImageService(GenerationService, image_pb2_grpc.ImageServicer):
    def ListModels(self, request, context):  # noqa: N802 - gRPC method name
        return image_pb2.ListImageModelsReply(models=self._engine.models())

    def Generate(self, request, context):  # noqa: N802
        self.require_ready(context)
        try:
            plan = build_plan(request)
            check_files(plan)
            problem = None
        except ValueError as error:
            problem = str(error)
        if problem is not None:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)
        yield from self.stream(
            context, plan,
            lambda done, total, stage: image_pb2.ImageEvent(progress=image_pb2.Progress(done=done, total=total, stage=stage)),
            self._result,
        )

    @staticmethod
    def _result(out: GenerationOutput) -> image_pb2.ImageEvent:
        for image in out.images:
            if not Path(image.path).is_file():
                raise RuntimeError(f"the engine finished but {image.path} was not written")
        result = image_pb2.ImageResult(images=out.images, metrics_json=json.dumps(out.metrics, default=str))
        return image_pb2.ImageEvent(result=result)
