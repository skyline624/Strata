"""`Video` gRPC service: validation of the request and video events; the generic part is serveur_ia_diffsynth.service."""

from __future__ import annotations

import json
from pathlib import Path

import grpc
from serveur_ia_diffsynth.service import GenerationService
from serveur_ia_engine.proto.video.v1 import video_pb2, video_pb2_grpc

from .engine_base import GenerationOutput, probe_previous
from .plan import build_plan, check_files


class VideoService(GenerationService, video_pb2_grpc.VideoServicer):
    def ListModels(self, request, context):  # noqa: N802 - gRPC method name
        return video_pb2.ListVideoModelsReply(models=self._engine.models())

    def Generate(self, request, context):  # noqa: N802
        self.require_ready(context)
        try:
            previous = None
            if request.continue_from_path:
                if not Path(request.continue_from_path).is_file():
                    raise ValueError(f"file not found: {request.continue_from_path}")
                previous = probe_previous(Path(request.continue_from_path))
            plan = build_plan(request, self._engine.family, previous)
            check_files(plan)
            problem = None
        except ValueError as error:
            problem = str(error)
        if problem is not None:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)
        yield from self.stream(
            context, plan,
            lambda done, total, stage: video_pb2.VideoEvent(progress=video_pb2.Progress(done=done, total=total, stage=stage)),
            lambda out: video_pb2.VideoEvent(result=self._result(plan.output_path, out)),
        )

    @staticmethod
    def _result(output_path: Path, out: GenerationOutput) -> video_pb2.VideoResult:
        if not output_path.is_file():
            raise RuntimeError(f"the engine finished but {output_path} was not written")
        return video_pb2.VideoResult(
            output_path=str(output_path), width=out.width, height=out.height, frames=out.frames, fps=out.fps,
            seed=out.seed, duration_seconds=out.frames / out.fps, metrics_json=json.dumps(out.metrics, default=str))
