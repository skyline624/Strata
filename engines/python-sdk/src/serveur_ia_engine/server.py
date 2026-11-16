"""Engine host: gRPC server on a Unix socket with the Engine service (Describe/Health/Shutdown)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent import futures
from datetime import UTC, datetime
from pathlib import Path

import grpc

from .proto.engine.v1 import engine_pb2, engine_pb2_grpc

log = logging.getLogger("serveur_ia_engine")


class JsonFormatter(logging.Formatter):
    """One JSON object per line: {"ts","level","msg", ...}."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower().replace("warning", "warn"),
            "msg": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging(level: int = logging.INFO) -> None:
    """Send JSON logs to stdout (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, "_serveur_ia", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        handler._serveur_ia = True  # type: ignore[attr-defined]
        root.addHandler(handler)


class StateTracker:
    """Thread-safe engine state reported by Health. Starts as STARTING; the engine flips it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = engine_pb2.ENGINE_STATE_STARTING
        self._message = ""
        self._models: list[engine_pb2.LoadedModel] = []
        self._gpus: list[engine_pb2.GpuUsage] = []

    def set_ready(self, message: str = "") -> None:
        self._set(engine_pb2.ENGINE_STATE_READY, message)

    def set_busy(self, message: str = "") -> None:
        self._set(engine_pb2.ENGINE_STATE_BUSY, message)

    def set_failed(self, message: str) -> None:
        self._set(engine_pb2.ENGINE_STATE_FAILED, message)

    def set_models(self, models: Iterable[tuple[str, int]]) -> None:
        """Loaded models as (id, vram_bytes)."""
        with self._lock:
            self._models = [engine_pb2.LoadedModel(id=i, vram_bytes=v) for i, v in models]

    def set_gpus(self, gpus: Iterable[tuple[int, int]]) -> None:
        """VRAM use as (index inside CUDA_VISIBLE_DEVICES, bytes)."""
        with self._lock:
            self._gpus = [engine_pb2.GpuUsage(index=i, vram_used_bytes=v) for i, v in gpus]

    @property
    def state(self) -> int:
        with self._lock:
            return self._state

    def report(self) -> engine_pb2.HealthReport:
        with self._lock:
            return engine_pb2.HealthReport(state=self._state, message=self._message, gpus=self._gpus)

    def models(self) -> list[engine_pb2.LoadedModel]:
        with self._lock:
            return list(self._models)

    def _set(self, state: int, message: str) -> None:
        with self._lock:
            self._state = state
            self._message = message


class _EngineServicer(engine_pb2_grpc.EngineServicer):
    def __init__(self, engine_id: str, module: str, version: str, capabilities: Sequence[str],
                 state: StateTracker, stop: Callable[[float], None]) -> None:
        self._engine_id, self._module, self._version = engine_id, module, version
        self._capabilities = list(capabilities)
        self._state = state
        self._stop = stop

    def Describe(self, request, context):  # noqa: N802 - gRPC method name
        return engine_pb2.EngineDescription(
            id=self._engine_id, module=self._module, version=self._version,
            capabilities=self._capabilities, models=self._state.models(),
        )

    def Health(self, request, context):  # noqa: N802
        return self._state.report()

    def Shutdown(self, request, context):  # noqa: N802
        log.info("shutdown requested, grace %ss", request.grace_seconds)
        # Reply first: the server is stopped from another thread.
        threading.Thread(target=self._stop, args=(max(1, request.grace_seconds),), daemon=True).start()
        return engine_pb2.ShutdownReply()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the launch convention: --socket (required), --engine-id, --profile. Other args are ignored."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--engine-id", default=os.environ.get("SERVEURIA_ENGINE_ID"))
    parser.add_argument("--profile", default=None)
    return parser.parse_known_args(argv)[0]


def serve(
    socket_path: str,
    engine_id: str | None,
    module: str,
    version: str,
    capabilities: Sequence[str],
    register: Callable[[grpc.Server], None] | None = None,
    *,
    state: StateTracker | None = None,
    max_workers: int = 16,
) -> None:
    """Serve the Engine service plus whatever ``register(server)`` adds, until Shutdown or SIGTERM.

    Pass your own ``state`` to flip it (set_ready/set_busy/set_failed) from your code.
    """
    setup_logging()
    state = state or StateTracker()
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[("grpc.max_receive_message_length", 256 * 1024 * 1024)],
    )

    def stop(grace: float) -> None:
        server.stop(grace).wait()

    engine_pb2_grpc.add_EngineServicer_to_server(
        _EngineServicer(engine_id or module, module, version, capabilities, state, stop), server
    )
    if register:
        register(server)

    Path(socket_path).parent.mkdir(parents=True, exist_ok=True)
    Path(socket_path).unlink(missing_ok=True)  # stale socket from a previous run
    if server.add_insecure_port(f"unix:{socket_path}") == 0:
        raise RuntimeError(f"cannot listen on unix:{socket_path}")
    server.start()
    log.info("engine %s (%s) listening on %s", engine_id or module, module, socket_path)

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: threading.Thread(target=stop, args=(5,), daemon=True).start())
    server.wait_for_termination()
    log.info("engine stopped")
