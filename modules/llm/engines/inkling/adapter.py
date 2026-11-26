"""Host the Serveur IA LLM contract in front of vLLM's private Unix socket."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

import grpc
import httpx

from engine_memory import standby_socket

from serveur_ia_engine.llm_bridge import openai_request, run_hosted
from serveur_ia_engine.proto.engine.v1 import engine_pb2
from serveur_ia_engine.proto.llm.v1 import llm_pb2, llm_pb2_grpc
from serveur_ia_engine.server import StateTracker


MODEL = "inkling-2-mini"
VERSION = "0.1.1"
FINISH_REASONS = {
    "stop": llm_pb2.FINISH_REASON_STOP,
    "length": llm_pb2.FINISH_REASON_LENGTH,
    "tool_calls": llm_pb2.FINISH_REASON_TOOL_CALLS,
}


def abort_http(context, error):
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        if status in (400, 413, 422):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, error.response.text)
    context.abort(grpc.StatusCode.UNAVAILABLE, f"vLLM: {error}")


async def receive(events, cancelled):
    pending = asyncio.create_task(anext(events))
    try:
        while not cancelled.is_set():
            done, _ = await asyncio.wait((pending,), timeout=0.1)
            if done:
                return pending.result()
        raise asyncio.CancelledError
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


class Inkling(llm_pb2_grpc.LlmServicer):
    def __init__(self, socket, context_length, state):
        self.socket = socket
        self.context_length = context_length
        self.state = state

    def client(self):
        return httpx.Client(
            base_url="http://localhost",
            transport=httpx.HTTPTransport(uds=self.socket),
            timeout=httpx.Timeout(120.0, connect=2.0),
        )

    def suspend(self):
        with self.client() as client:
            reply = client.post("/sleep", params={"level": 1, "mode": "wait"}, timeout=100)
            reply.raise_for_status()
            if reply.json().get("status") != "sleeping":
                raise RuntimeError("vLLM did not enter standby.")

    def resume(self):
        with self.client() as client:
            reply = client.post("/wake_up", timeout=100)
            reply.raise_for_status()
            if reply.json().get("status") != "awake":
                raise RuntimeError("vLLM did not wake from standby.")

    async def completions(self, body):
        async with httpx.AsyncClient(
            base_url="http://localhost",
            transport=httpx.AsyncHTTPTransport(uds=self.socket),
            timeout=httpx.Timeout(None, connect=2.0),
        ) as client:
            async with client.stream("POST", "/v1/chat/completions", json=body) as response:
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        yield json.loads(data)

    def body(self, request, context):
        if self.state.state != engine_pb2.ENGINE_STATE_READY:
            context.abort(grpc.StatusCode.UNAVAILABLE, "Inkling is starting")
        if request.model and request.model != MODEL:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown Inkling model '{request.model}'")
        try:
            return {**openai_request(request), "model": MODEL}
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))

    def Generate(self, request, context):
        body = self.body(request, context)
        body.update(stream=True, stream_options={"include_usage": True})
        # Inkling defaults to a sampling policy of its own; vLLM represents disabled top-k as -1.
        if body.get("top_k") == 0:
            body["top_k"] = -1
        cancelled = Event()
        if not context.add_callback(cancelled.set):
            return
        events = self.completions(body)
        finish = llm_pb2.Finish()
        with asyncio.Runner() as runner:
            try:
                while True:
                    chunk = runner.run(receive(events, cancelled))
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                        finish.usage.prompt_tokens = usage["prompt_tokens"]
                        finish.usage.completion_tokens = usage["completion_tokens"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        if text := delta.get("content"):
                            yield llm_pb2.GenerateChunk(text_delta=text)
                        if reasoning := delta.get("reasoning") or delta.get("reasoning_content"):
                            yield llm_pb2.GenerateChunk(reasoning_delta=reasoning)
                        for call in delta.get("tool_calls") or []:
                            function = call.get("function") or {}
                            yield llm_pb2.GenerateChunk(tool_call=llm_pb2.ToolCallDelta(
                                index=call["index"], id=call.get("id") or "",
                                name=function.get("name") or "", arguments_delta=function.get("arguments") or "",
                            ))
                        if reason := choice.get("finish_reason"):
                            finish.reason = FINISH_REASONS.get(reason, llm_pb2.FINISH_REASON_ERROR)
            except StopAsyncIteration:
                finish.reason = finish.reason or llm_pb2.FINISH_REASON_ERROR
                yield llm_pb2.GenerateChunk(finish=finish)
            except asyncio.CancelledError:
                return
            except httpx.HTTPError as error:
                abort_http(context, error)
            finally:
                runner.run(events.aclose())

    def CountTokens(self, request, context):
        body = self.body(request, context)
        try:
            with self.client() as client:
                response = client.post("/tokenize", json=body)
                response.raise_for_status()
                return llm_pb2.CountTokensReply(tokens=response.json()["count"])
        except httpx.HTTPError as error:
            abort_http(context, error)

    def ListModels(self, request, context):
        return llm_pb2.ListModelsReply(models=[llm_pb2.ModelInfo(
            id=MODEL, context_length=self.context_length, vision=True, tools=True, reasoning=True,
        )])


def run_vllm(engine, model_dir):
    if not (model_dir / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Install or import {MODEL} through the model catalog first: {model_dir}")
    command = [
        str(Path(sys.executable).with_name("vllm")), "serve", str(model_dir),
        "--uds", engine.socket, "--served-model-name", MODEL,
        "--enable-sleep-mode", "--sleep-mode-offload-cudagraph",
        "--tensor-parallel-size", "2", "--max-model-len", str(engine.context_length),
        "--dtype", "bfloat16", "--kv-cache-dtype", "auto",
        "--max-num-seqs", "6", "--max-num-batched-tokens", "1024", "--no-async-scheduling",
        "--reasoning-parser", "inkling", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
        "--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
    ]
    # Keep vLLM and its workers in the process group owned by the Brain.
    with subprocess.Popen(command, env={**os.environ, "VLLM_SERVER_DEV_MODE": "1"}) as process:
        try:
            with engine.client() as client:
                while process.poll() is None:
                    try:
                        if client.get("/health", timeout=2).is_success:
                            engine.state.set_models([(MODEL, 0)])
                            engine.state.set_ready()
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(1)
            raise RuntimeError(f"vLLM exited with status {process.wait()}")
        finally:
            if process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=5)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--engine-id", default="inkling")
    parser.add_argument("--profile")
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--context", type=int, default=131072, choices=(131072, 262144))
    args = parser.parse_args()

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with TemporaryDirectory(prefix="sia-inkling-", dir="/tmp") as directory:
        state = StateTracker()
        engine = Inkling(str(Path(directory) / "vllm.sock"), args.context, state)
        with standby_socket(args.socket, engine.suspend, engine.resume):
            return run_hosted(
                lambda: run_vllm(engine, args.models_dir / MODEL),
                socket_path=args.socket, engine_id=args.engine_id, version=VERSION, bridge=engine, state=state,
            )


if __name__ == "__main__":
    sys.exit(main())
