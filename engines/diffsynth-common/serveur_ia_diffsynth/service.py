"""gRPC plumbing every DiffSynth engine service shares: start-up state, one generation at a time, progress and extra
events streamed from a worker thread, cooperative cancel. A module's service (Video, Image) subclasses it and adds
its own validation and its own event types."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

import grpc
from serveur_ia_engine import StateTracker

from .errors import status_for
from .jobs import Cancelled, Job, release_gpu

log = logging.getLogger("serveur_ia_diffsynth")
_END = object()


class GenerationService:
    """`engine` offers `family`, `load()`, `loaded_models()` and `generate(job)` (the module's engine protocol)."""

    def __init__(self, engine: Any, state: StateTracker) -> None:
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

    # --- Generate ------------------------------------------------------------------------------------------------

    def require_ready(self, context: grpc.ServicerContext) -> None:
        if self._failure is not None:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"the engine failed to start: {self._failure}")
        if not self._ready.is_set():
            context.abort(grpc.StatusCode.UNAVAILABLE, "the engine is still starting")

    def stream(self, context: grpc.ServicerContext, plan: Any, progress_event: Callable[[float, float, str], Any],
               result_event: Callable[[Any], Any]) -> Iterator[Any]:
        """Run `engine.generate` on a worker thread and yield its events.

        `progress_event(done, total, stage)` builds the module's progress event; `result_event(output)` builds its final
        event (a RuntimeError there becomes INTERNAL). Whatever the engine passes to `job.emit` is yielded as is."""
        if not self._busy.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "a generation is already running on this engine")

        cancel = threading.Event()
        context.add_callback(cancel.set)  # client cancelled or disconnected
        events: queue.Queue = queue.Queue()
        job = Job(plan, lambda done, total, stage: events.put(("progress", done, total, stage)), cancel.is_set,
                  emit=lambda event: events.put(("event", event)))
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
                error.__traceback__ = None  # its frames hold the pipeline (and its VRAM) for as long as the event is queued
                events.put(("error", error))
            finally:
                # The engine's own release ran while the exception was in flight: its traceback still held the models of
                # the stage. Now that it is gone, give that memory back (otherwise ~14 GiB stay taken after a cancel).
                release_gpu()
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
                yield progress_event(*payload)
            elif kind == "event":
                yield payload[0]
            elif kind == "result":
                try:
                    final = result_event(payload[0])
                except RuntimeError as error:
                    context.abort(grpc.StatusCode.INTERNAL, str(error))
                yield final
            elif kind == "error":
                code, message = status_for(payload[0])
                context.abort(code, message)
            else:  # cancelled, or the worker is done
                return
