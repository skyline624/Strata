"""gRPC adapter tests for Strata and Maya, with the engines' own mock engine (no GPU, no model).

Run (Linux, Unix sockets needed):
    pip install -r modules/llm/engines/strata/requirements.txt -e engines/python-sdk pytest tokenizers
    pytest modules/llm/engines/tests
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import grpc
import pytest

from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.llm.v1 import llm_pb2, llm_pb2_grpc

ENGINES = Path(__file__).resolve().parents[1]
SCRIPT = "Thinking about it.</think>\n\nHello from the mock engine."
TOOL_SCRIPT = (
    "Let me check.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>"
)
LONG_SCRIPT = "Thinking.</think>\n\n" + "word " * 400


def _slow_args(engine: str) -> tuple[list[str], dict[str, str]]:
    if engine == "strata":
        return ["--script-delay", "0.05"], {}
    return [], {"MAYA_MOCK_TOK_S": "20"}


class Adapter:
    def __init__(self, engine: str, script: str, slow: bool) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.path = str(self.dir / "e.sock")
        extra, env = _slow_args(engine) if slow else ([], {})
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "serve.grpc_adapter", "--socket", self.path, "--engine-id", f"{engine}-test",
             "--profile", "normal", "--engine", "mock", "--script", script, *extra],
            cwd=ENGINES / engine, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.channel = grpc.insecure_channel(f"unix:{self.path}")
        self.engine = engine_pb2_grpc.EngineStub(self.channel)
        self.llm = llm_pb2_grpc.LlmStub(self.channel)
        self._wait_ready()

    def _wait_ready(self, timeout: float = 90) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            assert self.proc.poll() is None, f"adapter exited early:\n{self.proc.stdout.read()}"
            try:
                if self.engine.Health(engine_pb2.HealthRequest(), timeout=2).state == engine_pb2.ENGINE_STATE_READY:
                    return
            except grpc.RpcError:
                pass
            time.sleep(0.2)
        self.close()
        pytest.fail("adapter never became READY")

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        self.channel.close()


def _request(text: str = "Say hello", **kw) -> llm_pb2.GenerateRequest:
    msg = llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=[llm_pb2.ContentPart(text=text)])
    return llm_pb2.GenerateRequest(model="mock", messages=[msg], **kw)


@pytest.fixture(params=["strata", "maya"])
def engine_name(request) -> str:
    return request.param


@pytest.fixture
def adapter(engine_name):
    a = Adapter(engine_name, SCRIPT, slow=False)
    yield a
    a.close()


@pytest.fixture
def tool_adapter(engine_name):
    a = Adapter(engine_name, TOOL_SCRIPT, slow=False)
    yield a
    a.close()


@pytest.fixture
def slow_adapter(engine_name):
    a = Adapter(engine_name, LONG_SCRIPT, slow=True)
    yield a
    a.close()


def test_describe_and_health(adapter, engine_name):
    d = adapter.engine.Describe(engine_pb2.DescribeRequest())
    assert (d.id, d.module) == (f"{engine_name}-test", "llm")
    assert {"generate", "count_tokens", "list_models"} <= set(d.capabilities)
    assert adapter.engine.Health(engine_pb2.HealthRequest()).state == engine_pb2.ENGINE_STATE_READY


def test_generate_streams_text_finish_and_usage(adapter):
    chunks = list(adapter.llm.Generate(_request()))
    text = "".join(c.text_delta for c in chunks)
    reasoning = "".join(c.reasoning_delta for c in chunks)
    assert "Hello from the mock engine." in text
    assert "Thinking about it." in reasoning + text
    assert len(chunks) > 2, "the answer must stream in several chunks"
    finish = chunks[-1].finish
    assert finish.reason == llm_pb2.FINISH_REASON_STOP
    assert finish.usage.prompt_tokens > 0 and finish.usage.completion_tokens > 0
    assert sum(1 for c in chunks if c.WhichOneof("chunk") == "finish") == 1


def test_generate_returns_tool_calls(tool_adapter):
    weather = llm_pb2.Tool(
        name="get_weather", description="Weather of a city",
        parameters_json='{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}')
    chunks = list(tool_adapter.llm.Generate(_request("Weather in Paris?", tools=[weather], tool_choice="auto")))
    calls = [c.tool_call for c in chunks if c.WhichOneof("chunk") == "tool_call"]
    assert calls and calls[0].name == "get_weather" and calls[0].id
    assert '"Paris"' in "".join(c.arguments_delta for c in calls)
    assert chunks[-1].finish.reason == llm_pb2.FINISH_REASON_TOOL_CALLS


def test_generate_respects_max_tokens(adapter):
    chunks = list(adapter.llm.Generate(_request(max_tokens=3)))
    assert chunks[-1].finish.reason == llm_pb2.FINISH_REASON_LENGTH
    assert chunks[-1].finish.usage.completion_tokens == 3


def test_generate_rejects_empty_conversation(adapter):
    with pytest.raises(grpc.RpcError) as e:
        list(adapter.llm.Generate(llm_pb2.GenerateRequest(model="mock")))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_image_without_vision_is_invalid_argument(adapter):
    png = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d4944415478da63fcffff3f0300090002fe9ac2830000000049454e44ae426082")
    msg = llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=[
        llm_pb2.ContentPart(text="what is this?"), llm_pb2.ContentPart(image=llm_pb2.Image(data=png, mime_type="image/png"))])
    with pytest.raises(grpc.RpcError) as e:
        list(adapter.llm.Generate(llm_pb2.GenerateRequest(model="mock", messages=[msg])))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_cancel_stops_generation_and_frees_the_engine(slow_adapter):
    call = slow_adapter.llm.Generate(_request())
    assert next(call).WhichOneof("chunk") is not None
    call.cancel()
    with pytest.raises(grpc.RpcError) as e:
        list(call)
    assert e.value.code() == grpc.StatusCode.CANCELLED
    # The cancelled run released the engine: a new request is served well before the long script could end.
    started = time.time()
    chunks = list(slow_adapter.llm.Generate(_request(max_tokens=2), timeout=20))
    assert chunks[-1].finish.reason == llm_pb2.FINISH_REASON_LENGTH
    assert time.time() - started < 15


def test_count_tokens(adapter):
    def count(text: str) -> int:
        msg = llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=[llm_pb2.ContentPart(text=text)])
        return adapter.llm.CountTokens(llm_pb2.CountTokensRequest(model="mock", messages=[msg])).tokens

    assert 0 < count("hi") < count("hi " * 50)


def test_list_models(adapter):
    models = adapter.llm.ListModels(llm_pb2.ListModelsRequest()).models
    assert len(models) == 1
    assert models[0].id and models[0].context_length > 0 and models[0].tools


def test_shutdown_stops_the_process(adapter):
    adapter.engine.Shutdown(engine_pb2.ShutdownRequest(grace_seconds=2))
    assert adapter.proc.wait(timeout=45) == 0
