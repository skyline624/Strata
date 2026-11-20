"""`Model3d` gRPC service: start-up state, one generation at a time, progress streamed from a worker thread, cooperative cancel."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
from collections.abc import Iterator
from typing import Any

import grpc
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.model3d.v1 import model3d_pb2, model3d_pb2_grpc

from .engine import Cancelled, Job, is_out_of_memory
from .plan import Plan, build_plan, check_files

log = logging.getLogger("serveur_ia_model3d")
_END = object()

LEAK_LIMIT_MIB = 1024
EXIT_DELAY_S = 2.0
_exit = os._exit  # replaced in the tests

OUT_OF_MEMORY = (
    "La carte graphique manque de mémoire pour cette demande : essayez la résolution 1024_cascade, "
    "moins de faces ou une texture plus petite."
)


def _release_gpu() -> None:
    try:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort, and torch is absent from the unit tests
        pass


def _leaked_mib(engine) -> int:
    try:
        return engine.leaked_mib() if hasattr(engine, "leaked_mib") else 0
    except Exception:  # noqa: BLE001 - a broken CUDA context counts as a leak
        return LEAK_LIMIT_MIB + 1


class Model3dService(model3d_pb2_grpc.Model3dServicer):
    """`engine` offers `family`, `load()`, `loaded_models()`, `gpu_usage()` and `generate(job, plan)` (pixal3d.Pixal3DResident)."""

    def __init__(self, engine: Any, state: StateTracker) -> None:
        self._engine = engine
        self._state = state
        self._ready = threading.Event()
        self._failure: str | None = None
        self._busy = threading.Lock()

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
        self._state.set_gpus(self._engine.gpu_usage())
        self._state.set_ready()
        self._ready.set()
        log.info("engine %s ready", self._engine.family)

    def Generate(self, request, context) -> Iterator[model3d_pb2.GenerateEvent]:  # noqa: N802 - gRPC method name
        if self._failure is not None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"the engine failed to start: {self._failure}")
        if not self._ready.is_set():
            context.abort(grpc.StatusCode.UNAVAILABLE, "the engine is still starting")
        plan = self._plan(context, request)
        if not self._busy.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "a generation is already running on this engine")

        cancel = threading.Event()
        context.add_callback(cancel.set)  # client cancelled or disconnected
        events: queue.Queue = queue.Queue()
        job = Job(lambda done, total, stage: events.put(("progress", done, total, stage)), cancel.is_set)
        self._state.set_busy()

        def work() -> None:
            # Owns the busy lock: after a cancel the handler returns at once, but the cards are free only when this ends.
            failed = False
            try:
                events.put(("result", self._engine.generate(job, plan)))
            except Cancelled:
                log.info("generation cancelled")
                events.put(("cancelled", None))
            except BaseException as error:  # noqa: BLE001
                log.exception("generation failed")
                failed = True
                link: BaseException | None = error
                while link is not None:  # their frames hold the pipeline tensors for as long as the event is queued
                    link.__traceback__ = None
                    link = link.__cause__ or link.__context__
                events.put(("error", error))
            finally:
                _release_gpu()
                if failed and (leaked := _leaked_mib(self._engine)) > LEAK_LIMIT_MIB:
                    # Seen after an out of memory in the decode: ~7 GB stayed allocated and every later request failed. A
                    # fresh process is the only clean state; the brain starts one for the next request.
                    # The error reaches the caller first; the busy lock stays held so nothing else starts meanwhile.
                    log.error("%d MiB still allocated after the failure, exiting", leaked)
                    events.put((_END, None))
                    threading.Timer(EXIT_DELAY_S, _exit, (70,)).start()
                    return
                try:
                    self._state.set_gpus(self._engine.gpu_usage())
                except Exception:  # noqa: BLE001 - telemetry is best effort
                    pass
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
                yield model3d_pb2.GenerateEvent(progress=model3d_pb2.Progress(done=done, total=total, stage=stage))
            elif kind == "result":
                path, stats = payload[0]
                yield model3d_pb2.GenerateEvent(
                    result=model3d_pb2.GenerateResult(output_path=path, stats_json=json.dumps(stats)))
            elif kind == "error":
                error = payload[0]
                while events.get()[0] != _END:  # the caller sees the error only once the engine is READY again
                    pass
                if is_out_of_memory(error):
                    context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, OUT_OF_MEMORY)
                context.abort(grpc.StatusCode.INTERNAL, f"{type(error).__name__}: {error}")
            else:  # cancelled, or the worker is done
                return

    @staticmethod
    def _plan(context: grpc.ServicerContext, request) -> Plan:
        try:
            plan = build_plan(request)
            check_files(plan)
            return plan
        except ValueError as error:
            problem = str(error)
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)
