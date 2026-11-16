import json
import logging
import tempfile
import threading
from pathlib import Path

import grpc
import pytest

import serveur_ia_engine
from serveur_ia_engine import StateTracker, parse_args, serve
from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.llm.v1 import llm_pb2, llm_pb2_grpc


def test_version():
    assert serveur_ia_engine.__version__ == "0.1.0"


def test_parse_args_reads_the_launch_convention_and_ignores_the_rest():
    a = parse_args(["--socket", "/s.sock", "--engine-id", "x", "--profile", "game", "--max-context", "5"])
    assert (a.socket, a.engine_id, a.profile) == ("/s.sock", "x", "game")


def test_parse_args_requires_socket():
    with pytest.raises(SystemExit):
        parse_args(["--engine-id", "x"])


def test_state_tracker_transitions():
    s = StateTracker()
    assert s.report().state == engine_pb2.ENGINE_STATE_STARTING
    s.set_gpus([(0, 5)])
    s.set_busy()
    assert s.report().state == engine_pb2.ENGINE_STATE_BUSY
    s.set_failed("boom")
    r = s.report()
    assert (r.state, r.message, r.gpus[0].vram_used_bytes) == (engine_pb2.ENGINE_STATE_FAILED, "boom", 5)


def test_json_log_line(capsys):
    from serveur_ia_engine.server import JsonFormatter

    record = logging.LogRecord("n", logging.WARNING, "f", 1, "hello %s", ("w",), None)
    entry = json.loads(JsonFormatter().format(record))
    assert entry["level"] == "warn" and entry["msg"] == "hello w" and "ts" in entry


class _Llm(llm_pb2_grpc.LlmServicer):
    def ListModels(self, request, context):  # noqa: N802
        return llm_pb2.ListModelsReply(models=[llm_pb2.ModelInfo(id="m")])


def test_serve_describe_health_register_and_shutdown():
    path = str(Path(tempfile.mkdtemp()) / "e.sock")
    state = StateTracker()
    state.set_models([("m", 42)])
    thread = threading.Thread(
        target=serve,
        args=(path, "py-1", "llm", "9.9", ["generate"]),
        kwargs={"register": lambda s: llm_pb2_grpc.add_LlmServicer_to_server(_Llm(), s), "state": state},
    )
    thread.start()
    channel = grpc.insecure_channel(f"unix:{path}")
    grpc.channel_ready_future(channel).result(timeout=10)
    engine = engine_pb2_grpc.EngineStub(channel)

    d = engine.Describe(engine_pb2.DescribeRequest())
    assert (d.id, d.module, d.version, list(d.capabilities)) == ("py-1", "llm", "9.9", ["generate"])
    assert (d.models[0].id, d.models[0].vram_bytes) == ("m", 42)
    assert engine.Health(engine_pb2.HealthRequest()).state == engine_pb2.ENGINE_STATE_STARTING
    state.set_ready()
    assert engine.Health(engine_pb2.HealthRequest()).state == engine_pb2.ENGINE_STATE_READY
    assert llm_pb2_grpc.LlmStub(channel).ListModels(llm_pb2.ListModelsRequest()).models[0].id == "m"

    engine.Shutdown(engine_pb2.ShutdownRequest(grace_seconds=2))
    thread.join(timeout=10)
    assert not thread.is_alive()
    channel.close()
