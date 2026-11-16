"""Glue for LLM engines whose own service layer already speaks OpenAI-style requests in-process.

Strata and Maya both ship a Python ``Service`` (``prepare`` + ``run``) behind an HTTP server. An adapter
subclasses :class:`LlmBridge` (three small methods) and calls :func:`run_hosted` to serve ``llm.proto`` next to
the service's own ``main()``.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import grpc

from .proto.engine.v1 import engine_pb2
from .proto.llm.v1 import llm_pb2, llm_pb2_grpc
from .server import StateTracker, serve

log = logging.getLogger("serveur_ia_engine")

_ROLES = {
    llm_pb2.ROLE_SYSTEM: "system",
    llm_pb2.ROLE_USER: "user",
    llm_pb2.ROLE_ASSISTANT: "assistant",
    llm_pb2.ROLE_TOOL: "tool",
}
_FINISH = {
    "stop": llm_pb2.FINISH_REASON_STOP,
    "length": llm_pb2.FINISH_REASON_LENGTH,
    "cancel": llm_pb2.FINISH_REASON_CANCELLED,
}


def free_port() -> int:
    """A free TCP port on 127.0.0.1 (for the service's debug HTTP server)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _message(m: llm_pb2.ChatMessage) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    for p in m.content:
        if p.WhichOneof("part") == "image":
            url = f"data:{p.image.mime_type or 'image/png'};base64,{base64.b64encode(p.image.data).decode()}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        else:
            parts.append({"type": "text", "text": p.text})
    out: dict[str, Any] = {"role": _ROLES.get(m.role, "user")}
    # Text-only content stays a plain string: the system role refuses parts.
    out["content"] = parts if any(p["type"] != "text" for p in parts) else "".join(p["text"] for p in parts)
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json or "{}"}}
            for c in m.tool_calls
        ]
    if m.tool_call_id:
        out["tool_call_id"] = m.tool_call_id
    if m.name:
        out["name"] = m.name
    if m.reasoning:
        out["reasoning_content"] = m.reasoning
    return out


def _tools(tools: Iterable[llm_pb2.Tool]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {
            "name": t.name, "description": t.description, "parameters": json.loads(t.parameters_json or "{}")}}
        for t in tools
    ]


def openai_request(request: llm_pb2.GenerateRequest | llm_pb2.CountTokensRequest) -> dict[str, Any]:
    """A gRPC request as an OpenAI chat-completions body (what the engines' ``openai_to_messages`` reads)."""
    req: dict[str, Any] = {"model": request.model, "messages": [_message(m) for m in request.messages]}
    if request.tools:
        req["tools"] = _tools(request.tools)
    if not isinstance(request, llm_pb2.GenerateRequest):
        return req
    choice = request.tool_choice
    if choice in ("auto", "none", "required"):
        req["tool_choice"] = choice
    elif choice:
        req["tool_choice"] = {"type": "function", "function": {"name": choice}}
    s = request.sampling
    for name in ("temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty"):
        if s.HasField(name):
            req[name] = getattr(s, name)
    if request.max_tokens:
        req["max_tokens"] = request.max_tokens
    if request.stop:
        req["stop"] = list(request.stop)
    if request.reasoning_effort:
        req["reasoning_effort"] = request.reasoning_effort
    return req


def with_prompt_tokens(events: Iterable[tuple[str, Any]], prompt_tokens: int) -> Iterator[tuple[str, Any]]:
    """Fill ``prompt_tokens`` in the final ``done`` payload when the service leaves it out."""
    try:
        for kind, x in events:
            yield kind, ({"prompt_tokens": prompt_tokens, **x} if kind == "done" else x)
    finally:
        close = getattr(events, "close", None)
        if close:
            close()


def vram_from_telemetry(service: Any) -> list[tuple[int, int]]:
    """Per-GPU VRAM use (index, bytes) from a service's telemetry; empty when it cannot say."""
    try:
        now = service.telemetry.snapshot().get("now") or {}
    except Exception:  # noqa: BLE001 - telemetry is best effort
        return []
    gpus = now.get("gpus") or ([{"index": 0, "mem_used": now.get("gpu_mem_used")}] if now.get("gpu_mem_used") else [])
    return [(int(g.get("index") or 0), int(g["mem_used"])) for g in gpus if g.get("mem_used") is not None]


class EngineNotReady(RuntimeError):
    """Raised by a bridge hook when the engine cannot take the call now (still loading, restarting): UNAVAILABLE."""


class LlmBridge(llm_pb2_grpc.LlmServicer):
    """``Llm`` service on top of an engine's ``prepare``/``run``. Subclasses implement the three hooks below.

    ``events`` yields ``(kind, payload)`` as ``Service.run`` does: ``("event", Event)`` with kind
    reasoning/content/tool_start/tool_args/tool_call, ``("done", {...})`` last, and ignorable ``ping``/``mcp``.
    """

    def events(self, request: llm_pb2.GenerateRequest, cancel: threading.Event) -> Iterator[tuple[str, Any]]:
        raise NotImplementedError

    def count(self, request: llm_pb2.CountTokensRequest) -> int:
        raise NotImplementedError

    def models(self) -> list[llm_pb2.ModelInfo]:
        raise NotImplementedError

    def Generate(self, request, context):  # noqa: N802 - gRPC method name
        cancel = threading.Event()
        context.add_callback(cancel.set)  # client cancelled or disconnected
        try:
            events = self.events(request, cancel)
        except ValueError as e:  # bad request (prompt too long, image without vision, ...)
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except EngineNotReady as e:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
        try:
            yield from self._chunks(events, cancel)
        finally:
            cancel.set()
            close = getattr(events, "close", None)
            if close:
                close()

    @staticmethod
    def _chunks(events: Iterable[tuple[str, Any]], cancel: threading.Event) -> Iterator[llm_pb2.GenerateChunk]:
        index: dict[str, int] = {}  # tool call id -> index, for calls sent piece by piece
        calls = 0
        try:
            for kind, x in events:
                if kind == "event":
                    if x.kind == "reasoning" and x.text:
                        yield llm_pb2.GenerateChunk(reasoning_delta=x.text)
                    elif x.kind == "content" and x.text:
                        yield llm_pb2.GenerateChunk(text_delta=x.text)
                    elif x.kind == "tool_start":
                        index[x.call.id] = calls
                        calls += 1
                        yield _call_chunk(index[x.call.id], x.call.id, x.call.name, "")
                    elif x.kind == "tool_args":
                        yield _call_chunk(index[x.call.id], "", "", x.text)
                    elif x.kind == "tool_call" and x.call.id not in index:
                        yield _call_chunk(calls, x.call.id, x.call.name, json.dumps(x.call.arguments, ensure_ascii=False))
                        calls += 1
                elif kind == "done":
                    reason = _FINISH.get(x.get("finish"), llm_pb2.FINISH_REASON_ERROR)
                    if calls and reason == llm_pb2.FINISH_REASON_STOP:
                        reason = llm_pb2.FINISH_REASON_TOOL_CALLS
                    if cancel.is_set():
                        reason = llm_pb2.FINISH_REASON_CANCELLED
                    yield llm_pb2.GenerateChunk(finish=llm_pb2.Finish(reason=reason, usage=llm_pb2.Usage(
                        prompt_tokens=x.get("prompt_tokens") or 0, completion_tokens=x.get("completion_tokens") or 0)))
                    return
        except Exception:  # noqa: BLE001 - mid-stream engine failure: end the stream properly
            log.exception("generation failed")
            yield llm_pb2.GenerateChunk(finish=llm_pb2.Finish(reason=llm_pb2.FINISH_REASON_ERROR))
            return
        # The run ended without a "done" event: tell the caller it was not a normal stop.
        yield llm_pb2.GenerateChunk(finish=llm_pb2.Finish(
            reason=llm_pb2.FINISH_REASON_CANCELLED if cancel.is_set() else llm_pb2.FINISH_REASON_ERROR))

    def CountTokens(self, request, context):  # noqa: N802
        try:
            return llm_pb2.CountTokensReply(tokens=self.count(request))
        except ValueError as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        except EngineNotReady as e:
            context.abort(grpc.StatusCode.UNAVAILABLE, str(e))

    def ListModels(self, request, context):  # noqa: N802
        return llm_pb2.ListModelsReply(models=self.models())


def _call_chunk(index: int, call_id: str, name: str, arguments: str) -> llm_pb2.GenerateChunk:
    return llm_pb2.GenerateChunk(tool_call=llm_pb2.ToolCallDelta(
        index=index, id=call_id, name=name, arguments_delta=arguments))


def run_hosted(
    service_main: Callable[[], int | None],
    *,
    socket_path: str,
    engine_id: str | None,
    version: str,
    bridge: LlmBridge,
    state: StateTracker,
    capabilities: Sequence[str] = ("generate", "count_tokens", "list_models"),
) -> int:
    """Serve ``bridge`` on ``socket_path`` while ``service_main`` (the engine's blocking main) runs here.

    The service keeps the main thread (it installs its own signal handlers and stops on KeyboardInterrupt).
    Health stays STARTING until the caller flips ``state``; a Shutdown RPC interrupts the main thread, and the
    gRPC server stops once ``service_main`` returns. Returns the exit code.
    """
    box: dict[str, grpc.Server] = {}
    finished = threading.Event()

    def host() -> None:
        serve(socket_path, engine_id, "llm", version, capabilities,
              register=lambda s: (llm_pb2_grpc.add_LlmServicer_to_server(bridge, s), box.setdefault("server", s)),
              state=state)
        if not finished.is_set():  # stopped by a Shutdown RPC
            # A real signal, not _thread.interrupt_main(): that does nothing when SIGINT is ignored (a job started
            # with '&' or nohup), and SIGTERM is the engines' own stop signal too.
            ignored = signal.getsignal(signal.SIGINT) in (signal.SIG_IGN, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM if ignored else signal.SIGINT)

    thread = threading.Thread(target=host, name="grpc-host", daemon=True)
    thread.start()
    code = 0
    try:
        code = service_main() or 0
    except KeyboardInterrupt:
        code = 0  # Ctrl+C or a Shutdown RPC: a clean stop
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if e.code:
            state.set_failed(str(e.code))
    except BaseException as e:  # noqa: BLE001
        log.exception("service crashed")
        state.set_failed(f"{type(e).__name__}: {e}")
        code = 1
    finally:
        finished.set()
        if state.state == engine_pb2.ENGINE_STATE_STARTING:
            state.set_failed("service stopped before it was ready")
        server = box.get("server")
        if server is not None:
            server.stop(5).wait()
        thread.join(timeout=10)
    return code


def poll_vram(service: Any, state: StateTracker, every_s: float = 5.0) -> None:
    """Start a daemon thread that refreshes ``state`` GPU usage from the service's telemetry."""
    def loop() -> None:
        while True:
            vram = vram_from_telemetry(service)
            state.set_gpus(vram)
            if vram:  # empty right at start-up: the models are re-sized once the telemetry has data
                state.set_models([(m.id, sum(b for _, b in vram)) for m in state.models()])
            time.sleep(every_s)

    threading.Thread(target=loop, name="vram-poll", daemon=True).start()


def render_config(template: str, out: str, values: dict[str, str], cuda_visible: str | None = None) -> str:
    """Write a JSON config template with ``{name}`` placeholders expanded (``values``) to ``out``; return ``out``.

    A ``"gpu"`` list is read as indices inside ``CUDA_VISIBLE_DEVICES`` (the engine contract) and mapped to the
    physical cards when ``cuda_visible`` is a list of numbers: the services set CUDA_VISIBLE_DEVICES from it.
    """
    text = open(template, encoding="utf-8-sig").read()
    for name, value in values.items():
        text = text.replace("{" + name + "}", json.dumps(value)[1:-1])
    cfg = json.loads(text)  # fails early on a broken template
    visible = [v.strip() for v in (cuda_visible or "").split(",")]
    gpu = cfg.get("gpu")
    if gpu is not None and visible and all(v.isdigit() for v in visible):
        cards = gpu if isinstance(gpu, list) else [gpu]
        mapped = [int(visible[i]) for i in cards]
        cfg["gpu"] = mapped if isinstance(gpu, list) else mapped[0]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return out
