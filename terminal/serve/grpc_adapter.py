"""serveur-ia: serve Strata's `Service` over gRPC (engine.proto + llm.proto) on a Unix socket.

    python -m serve.grpc_adapter --socket S --engine-id ID [--profile P] --config strata.json [service args]

The unknown arguments go to `serve.server.main` (for example `--engine mock --script "hi"` for tests, `--parallel 2`).
The service's own HTTP server stays on 127.0.0.1, on a free port, for debugging only.
Needs the SDK in the same environment: `pip install -e engines/python-sdk`.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as `python serve/grpc_adapter.py` too

from serveur_ia_engine import (EngineNotReady, LlmBridge, StateTracker, free_port, openai_request,  # noqa: E402
                               poll_vram, render_config, run_hosted, with_prompt_tokens)
from serveur_ia_engine.llm_bridge import vram_from_telemetry  # noqa: E402
from serveur_ia_engine.proto.llm.v1 import llm_pb2  # noqa: E402

from serve import server  # noqa: E402
from serve.frontend import forced_call, openai_to_messages  # noqa: E402

VERSION = "0.2.23"


class StrataBridge(LlmBridge):
    svc: server.Service | None = None

    def _service(self) -> server.Service:
        if self.svc is None:
            raise EngineNotReady("the engine is still starting")
        return self.svc

    def events(self, request, cancel):
        svc = self._service()
        req = svc.with_shared(openai_request(request), "openai")   # mirrors Handler._openai
        messages, tools, kw = openai_to_messages(req)
        if not messages:
            raise ValueError("messages is empty")
        force = svc.force_text(forced_call(req.get("tool_choice"), tools))
        server.stop_strings(req)
        server.check_request_sampling(req)
        max_new = int(req.get("max_tokens") or 0)   # 0: the rest of the context
        try:
            svc.load()
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
        except server.ClientGone:
            return iter(())
        except (server.GpuBusy, server.EngineStarting, server.EngineStuck, server.ModelBusy, RuntimeError) as e:
            raise EngineNotReady(str(e)) from e
        return with_prompt_tokens(svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True), len(ids))

    def count(self, request):
        svc = self._service()
        messages, tools, kw = openai_to_messages(openai_request(request))
        return len(svc.encode_prompt(messages, tools, kw, store=False))

    def models(self):
        svc = self.svc
        if svc is None:
            return []
        return [llm_pb2.ModelInfo(id=svc.model, context_length=svc.reported_ctx(), vision=svc.vision is not None,
                                  tools=True, reasoning=True)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--engine-id", default=None)
    ap.add_argument("--profile", default=None)   # informational: the profile's args are already in --config
    ap.add_argument("--config", help="JSON config template; {engineDir} {modelsDir} {dataDir} are expanded")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--data-dir", default=None)
    a, rest = ap.parse_known_args(argv)

    state, bridge = StateTracker(), StrataBridge()

    def ready(svc) -> None:
        bridge.svc = svc
        vram = vram_from_telemetry(svc)
        state.set_gpus(vram)
        state.set_models([(svc.model, sum(b for _, b in vram))])
        state.set_ready()
        poll_vram(svc, state)

    class HostedService(server.Service):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            bridge.svc = self

    server.Service = HostedService

    def lifecycle(kind, payload):
        if kind == "ready" and bridge.svc is not None:
            ready(bridge.svc)
    args = ["--host", "127.0.0.1", "--port", str(free_port())]
    if "--engine" not in rest:
        args += ["--engine", "strata"]
    if a.config:
        data = a.data_dir or tempfile.mkdtemp(prefix="serveur-ia-")
        values = {"engineDir": str(Path(__file__).resolve().parents[2]), "modelsDir": a.models_dir, "dataDir": data}
        rendered = Path(data) / "config" / f"{a.engine_id or "strata"}.json"
        args += ["--config", render_config(a.config, str(rendered), values, os.environ.get("CUDA_VISIBLE_DEVICES"))]
    def suspend() -> None:                          # serveur-ia: sleep (any error: the brain ends the engine and starts another)
        svc = bridge.svc
        if svc is None or not svc.loaded():
            raise RuntimeError("the engine is not running")
        svc.sleep()

    def resume() -> None:
        svc = bridge.svc
        if svc is None:
            raise RuntimeError("the engine is not running")
        svc.wake()

    try:
        from engine_memory import standby_socket
    except ImportError:                             # an SDK without the helper: no standby, the brain restarts as before
        return run_hosted(lambda: server.main(args + rest, lifecycle_event=lifecycle), socket_path=a.socket,
                          engine_id=a.engine_id, version=VERSION, bridge=bridge, state=state)
    with standby_socket(a.socket, suspend, resume):
        return run_hosted(lambda: server.main(args + rest, lifecycle_event=lifecycle), socket_path=a.socket, engine_id=a.engine_id,
                          version=VERSION, bridge=bridge, state=state)


if __name__ == "__main__":
    sys.exit(main())
