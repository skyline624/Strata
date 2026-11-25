import asyncio
import json
from threading import Event
import unittest
from unittest.mock import Mock, patch

import httpx

from adapter import Inkling, MODEL, llm_pb2, receive, StateTracker


class InklingAdapterTests(unittest.TestCase):
    def setUp(self):
        state = StateTracker()
        state.set_ready()
        self.engine = Inkling("/unused", 131072, state)
        self.context = Mock()
        self.context.add_callback.return_value = True

    def test_openai_stream_preserves_tool_deltas_reasoning_and_usage(self):
        fragments = [
            {"choices": [{"delta": {"reasoning": "Why", "content": "Answer"}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": "{\"x\":"}},
            ]}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "1}"}},
            ]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 7}},
        ]

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            body = json.loads(request.content)
            self.assertEqual(body["model"], MODEL)
            self.assertEqual(body["top_k"], -1)
            self.assertTrue(body["stream_options"]["include_usage"])
            stream = "".join(f"data: {json.dumps(fragment)}\n\n" for fragment in fragments)
            return httpx.Response(200, text=stream + "data: [DONE]\n\n")

        with patch("adapter.httpx.AsyncHTTPTransport", return_value=httpx.MockTransport(respond)):
            chunks = list(self.engine.Generate(llm_pb2.GenerateRequest(
                model=MODEL, sampling=llm_pb2.Sampling(top_k=0),
            ), self.context))
        self.assertEqual(chunks[0].text_delta, "Answer")
        self.assertEqual(chunks[1].reasoning_delta, "Why")
        self.assertEqual(chunks[2].tool_call.id, "call_1")
        self.assertEqual(chunks[2].tool_call.arguments_delta + chunks[3].tool_call.arguments_delta, '{"x":1}')
        self.assertEqual(chunks[4].finish.reason, llm_pb2.FINISH_REASON_TOOL_CALLS)
        self.assertEqual(chunks[4].finish.usage.prompt_tokens, 42)
        self.assertEqual(chunks[4].finish.usage.completion_tokens, 7)

    def test_count_tokens_uses_vllm_chat_template_with_tools(self):
        def respond(request):
            self.assertEqual(request.url.path, "/tokenize")
            body = json.loads(request.content)
            self.assertEqual(body["messages"][0]["content"], "Hello")
            self.assertEqual(body["tools"][0]["function"]["name"], "lookup")
            return httpx.Response(200, json={"count": 29})

        with patch("adapter.httpx.HTTPTransport", return_value=httpx.MockTransport(respond)):
            result = self.engine.CountTokens(llm_pb2.CountTokensRequest(
                model=MODEL,
                messages=[llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=[llm_pb2.ContentPart(text="Hello")])],
                tools=[llm_pb2.Tool(name="lookup", parameters_json='{"type":"object"}')],
            ), self.context)
        self.assertEqual(result.tokens, 29)

    def test_cancel_interrupts_wait_for_next_stream_chunk(self):
        async def exercise():
            cancelled = Event()
            closed = Event()

            async def stream():
                try:
                    asyncio.get_running_loop().call_soon(cancelled.set)
                    await asyncio.Future()
                    yield None
                finally:
                    closed.set()

            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(receive(stream(), cancelled), timeout=1)
            self.assertTrue(closed.is_set())

        asyncio.run(exercise())
