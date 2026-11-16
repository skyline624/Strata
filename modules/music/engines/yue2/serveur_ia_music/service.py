"""`Music` gRPC service: validation of the requests and song / score events; the generic part is
serveur_ia_diffsynth.service."""

from __future__ import annotations

import json

import grpc
from serveur_ia_diffsynth.service import GenerationService
from serveur_ia_engine.proto.music.v1 import music_pb2, music_pb2_grpc

from .engine_base import ScoreOutput, SongOutput
from .plan import MusicPlan, build_score_plan, build_song_plan, check_files


def _progress(done: float, total: float, stage: str) -> music_pb2.Progress:
    return music_pb2.Progress(done=done, total=total, stage=stage)


class MusicService(GenerationService, music_pb2_grpc.MusicServicer):
    def ListModels(self, request, context):  # noqa: N802 - gRPC method name
        return music_pb2.ListMusicModelsReply(models=self._engine.models())

    def GenerateSong(self, request, context):  # noqa: N802
        self.require_ready(context)
        plan = self._plan(context, build_song_plan, request)
        yield from self.stream(
            context, plan, lambda done, total, stage: music_pb2.SongEvent(progress=_progress(done, total, stage)),
            self._song_result)

    def GenerateScore(self, request, context):  # noqa: N802
        self.require_ready(context)
        plan = self._plan(context, build_score_plan, request)
        yield from self.stream(
            context, plan, lambda done, total, stage: music_pb2.ScoreEvent(progress=_progress(done, total, stage)),
            self._score_result)

    @staticmethod
    def _plan(context: grpc.ServicerContext, build, request) -> MusicPlan:
        try:
            plan = build(request)
            check_files(plan)
            return plan
        except ValueError as error:
            problem = str(error)
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)

    @staticmethod
    def _song_result(out: SongOutput) -> music_pb2.SongEvent:
        return music_pb2.SongEvent(result=music_pb2.SongResult(
            output_path=out.output_path, duration_seconds=out.duration_seconds, seed=out.seed, abc_score=out.abc_score,
            metrics_json=json.dumps(out.metrics, default=str)))

    @staticmethod
    def _score_result(out: ScoreOutput) -> music_pb2.ScoreEvent:
        return music_pb2.ScoreEvent(result=music_pb2.ScoreResult(
            abc_score=out.abc_score, seed=out.seed, metrics_json=json.dumps(out.metrics, default=str)))
