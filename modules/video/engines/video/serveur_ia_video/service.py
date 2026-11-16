"""`Video` gRPC service: one generation at a time, progress streamed from a worker thread, cooperative cancel."""

from __future__ import annotations

import json
import logging
import queue
import threading
from pathlib import Path

import grpc
from serveur_ia_diffsynth.errors import status_for
from serveur_ia_diffsynth.jobs import Cancelled, Job
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.video.v1 import video_pb2, video_pb2_grpc

from .engine_base import GenerationOutput, VideoEngine, probe_previous
from .plan import build_plan, check_files

log = logging.getLogger("serveur_ia_video")
_END = object()


class VideoService(video_pb2_grpc.VideoServicer):
    def __init__(self, engine: VideoEngine, state: StateTracker) -> None:
        self._engine = engine
        self._state = state
        self._ready = threading.Event()
        self._failure: str | None = None
        self._busy = threading.Lock()

    # --- start-up ------------------------------------------------------------------------------------------------

    def load(self) -> None:
        """Load the engine (called on a thread: Health says STARTING meanwhile), then flip the state."""
        try:
            self._engine.load()
        except BaseException as error:  # noqa: BLE001 - any start-up failure must reach Health
            log.exception("engine failed to load")
            self._failure = f"{type(error).__name__}: {error}"
            self._state.set_failed(self._failure)
            return
        self._state.set_models(self._engine.loaded_models())
        self._report_gpus()
        self._state.set_ready()
        self._ready.set()
        log.info("engine %s ready", self._engine.family)

    def _report_gpus(self) -> None:
        try:
            import torch

            used = []
            for index in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(index)
                used.append((index, total - free))
            self._state.set_gpus(used)
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass

    # --- RPC -----------------------------------------------------------------------------------------------------

    def ListModels(self, request, context):  # noqa: N802 - gRPC method name
        return video_pb2.ListVideoModelsReply(models=self._engine.models())

    def Generate(self, request, context):  # noqa: N802
        if self._failure is not None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"the engine failed to start: {self._failure}")
        if not self._ready.is_set():
            context.abort(grpc.StatusCode.UNAVAILABLE, "the engine is still starting")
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
        if not self._busy.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "a generation is already running on this engine")

        cancel = threading.Event()
        context.add_callback(cancel.set)  # client cancelled or disconnected
        events: queue.Queue = queue.Queue()
        job = Job(plan, lambda done, total, stage: events.put(("progress", done, total, stage)), cancel.is_set)
        self._state.set_busy()

        def work() -> None:
            # Owns the busy lock: after a cancel the handler returns at once, but the GPU is free only when this ends.
            try:
                events.put(("result", self._engine.generate(job)))
            except Cancelled:
                log.info("generation cancelled")
                events.put(("cancelled", None))
            except BaseException as error:  # noqa: BLE001
                log.exception("generation failed")
                events.put(("error", error))
            finally:
                self._report_gpus()
                self._state.set_ready()
                self._busy.release()
                events.put((_END, None))

        threading.Thread(target=work, name="generate", daemon=True).start()
        while True:
            try:
                kind, *payload = events.get(timeout=0.5)
            except queue.Empty:
                if not context.is_active():
                    return
                continue
            if kind == "progress":
                done, total, stage = payload
                yield video_pb2.VideoEvent(progress=video_pb2.Progress(done=done, total=total, stage=stage))
            elif kind == "result":
                try:
                    result = self._result(plan.output_path, payload[0])
                except RuntimeError as error:
                    context.abort(grpc.StatusCode.INTERNAL, str(error))
                yield video_pb2.VideoEvent(result=result)
            elif kind == "error":
                code, message = status_for(payload[0])
                context.abort(code, message)
            else:  # cancelled, or the worker is done
                return

    @staticmethod
    def _result(output_path: Path, out: GenerationOutput) -> video_pb2.VideoResult:
        if not output_path.is_file():
            raise RuntimeError(f"the engine finished but {output_path} was not written")
        return video_pb2.VideoResult(
            output_path=str(output_path), width=out.width, height=out.height, frames=out.frames, fps=out.fps,
            seed=out.seed, duration_seconds=out.frames / out.fps, metrics_json=json.dumps(out.metrics, default=str))
