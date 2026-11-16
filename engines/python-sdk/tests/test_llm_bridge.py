import json
import threading
from types import SimpleNamespace

from serveur_ia_engine import LlmBridge, openai_request, render_config
from serveur_ia_engine.proto.llm.v1 import llm_pb2


def test_openai_request_maps_messages_tools_and_sampling():
    req = llm_pb2.GenerateRequest(
        model="m", tool_choice="get", max_tokens=7, stop=["x"], reasoning_effort="low",
        sampling=llm_pb2.Sampling(temperature=0.5, top_k=3),
        tools=[llm_pb2.Tool(name="get", description="d", parameters_json='{"type":"object"}')],
        messages=[
            llm_pb2.ChatMessage(role=llm_pb2.ROLE_SYSTEM, content=[llm_pb2.ContentPart(text="be brief")]),
            llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=[
                llm_pb2.ContentPart(text="look"),
                llm_pb2.ContentPart(image=llm_pb2.Image(data=b"\x01", mime_type="image/png"))]),
            llm_pb2.ChatMessage(role=llm_pb2.ROLE_ASSISTANT, reasoning="hm", tool_calls=[
                llm_pb2.ToolCall(id="c1", name="get", arguments_json='{"a":1}')]),
            llm_pb2.ChatMessage(role=llm_pb2.ROLE_TOOL, tool_call_id="c1", content=[llm_pb2.ContentPart(text="ok")]),
        ],
    )
    out = openai_request(req)
    assert out["messages"][0] == {"role": "system", "content": "be brief"}
    assert out["messages"][1]["content"][1]["image_url"]["url"] == "data:image/png;base64,AQ=="
    assert out["messages"][2]["tool_calls"][0]["function"] == {"name": "get", "arguments": '{"a":1}'}
    assert out["messages"][2]["reasoning_content"] == "hm"
    assert out["messages"][3]["tool_call_id"] == "c1"
    assert out["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert out["tool_choice"] == {"type": "function", "function": {"name": "get"}}
    assert (out["temperature"], out["top_k"], out["max_tokens"], out["stop"]) == (0.5, 3, 7, ["x"])
    assert "top_p" not in out and out["reasoning_effort"] == "low"


def test_chunks_map_events_and_cancel():
    call = SimpleNamespace(id="c1", name="get", arguments={"a": 1})
    events = [
        ("ping", None),
        ("event", SimpleNamespace(kind="reasoning", text="r", call=None)),
        ("event", SimpleNamespace(kind="content", text="t", call=None)),
        ("event", SimpleNamespace(kind="tool_call", text="", call=call)),
        ("done", {"finish": "stop", "prompt_tokens": 4, "completion_tokens": 2}),
    ]
    chunks = list(LlmBridge._chunks(events, threading.Event()))
    assert [c.WhichOneof("chunk") for c in chunks] == ["reasoning_delta", "text_delta", "tool_call", "finish"]
    assert chunks[2].tool_call.arguments_delta == '{"a": 1}'
    assert chunks[3].finish.reason == llm_pb2.FINISH_REASON_TOOL_CALLS
    assert chunks[3].finish.usage.prompt_tokens == 4

    cancel = threading.Event()
    cancel.set()
    last = list(LlmBridge._chunks([("done", {"finish": "cancel"})], cancel))[-1]
    assert last.finish.reason == llm_pb2.FINISH_REASON_CANCELLED


def test_chunks_report_error_when_the_run_ends_without_done():
    last = list(LlmBridge._chunks([], threading.Event()))[-1]
    assert last.finish.reason == llm_pb2.FINISH_REASON_ERROR


def test_render_config_expands_placeholders_and_maps_gpus(tmp_path):
    template = tmp_path / "t.json"
    template.write_text('{"exe": "{engineDir}/build/maya", "gpu": [0, 1], "args": ["--m", "{modelsDir}/x"]}')
    out = render_config(str(template), str(tmp_path / "out" / "c.json"), {"engineDir": "/e", "modelsDir": "C:\\m"}, "2,3")
    cfg = json.loads(open(out).read())
    assert cfg == {"exe": "/e/build/maya", "gpu": [2, 3], "args": ["--m", "C:\\m/x"]}
    # without CUDA_VISIBLE_DEVICES (or with UUIDs) the indices are left alone
    out = render_config(str(template), str(tmp_path / "c2.json"), {"engineDir": "", "modelsDir": ""}, "GPU-abc")
    assert json.loads(open(out).read())["gpu"] == [0, 1]
