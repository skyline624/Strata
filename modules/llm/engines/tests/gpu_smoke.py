"""GPU smoke test of an LLM engine adapter (Strata or Maya) over its gRPC socket. NOT part of the pytest run: it needs
the GPUs, the model weights and a running adapter. Start the adapter as the brain does, then point this script at it:

    CUDA_VISIBLE_DEVICES=0,1 <venv>/bin/python -m serve.grpc_adapter --socket /tmp/sia-strata.sock --engine-id strata \
        --profile normal --config config/ista-iq3_s.json --models-dir <models> --data-dir <data>      # cwd = engine dir
    <venv>/bin/python modules/llm/engines/tests/gpu_smoke.py --socket /tmp/sia-strata.sock [--vision] [--shutdown]

Checks (each prints OK/FAIL, the exit code is the number of failures): Health until READY (startup time, VRAM),
Describe, ListModels, CountTokens, plain Generate (tokens/s), Generate with a tool, reasoning_effort=high, cancellation
in the middle of a long answer (the engine must serve again), Generate with an image (--vision, needs Pillow), Shutdown
(--shutdown: the adapter must stop answering).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time

import grpc
from serveur_ia_engine.proto.engine.v1 import engine_pb2, engine_pb2_grpc
from serveur_ia_engine.proto.llm.v1 import llm_pb2, llm_pb2_grpc

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'OK  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(name)
    return ok


def user(text: str, image: bytes | None = None) -> llm_pb2.ChatMessage:
    parts = [llm_pb2.ContentPart(text=text)]
    if image:
        parts.insert(0, llm_pb2.ContentPart(image=llm_pb2.Image(data=image, mime_type="image/png")))
    return llm_pb2.ChatMessage(role=llm_pb2.ROLE_USER, content=parts)


class Run:
    """One Generate call: collected deltas, finish and timings."""

    def __init__(self) -> None:
        self.text, self.reasoning, self.calls, self.finish = "", "", {}, None
        self.first = self.t0 = self.t1 = 0.0

    @property
    def tok_s(self) -> float:
        n = self.finish.usage.completion_tokens if self.finish else 0
        return n / (self.t1 - self.first) if self.first and self.t1 > self.first else 0.0

    @property
    def reason(self) -> str:
        return llm_pb2.FinishReason.Name(self.finish.reason) if self.finish else "none"

    def note(self, c: llm_pb2.GenerateChunk) -> None:
        kind = c.WhichOneof("chunk")
        if kind and not self.first and kind != "finish":
            self.first = time.time()
        if kind == "text_delta":
            self.text += c.text_delta
        elif kind == "reasoning_delta":
            self.reasoning += c.reasoning_delta
        elif kind == "tool_call":
            d = self.calls.setdefault(c.tool_call.index, {"name": "", "args": ""})
            d["name"] += c.tool_call.name
            d["args"] += c.tool_call.arguments_delta
        elif kind == "finish":
            self.finish = c.finish


def generate(llm, model: str, messages, *, stop_after: int = 0, **kw) -> Run:
    """Run a Generate call; stop_after > 0 cancels the stream after that many chunks."""
    r = Run()
    r.t0 = time.time()
    stream = llm.Generate(llm_pb2.GenerateRequest(model=model, messages=messages, **kw), timeout=900)
    n = 0
    try:
        for c in stream:
            r.note(c)
            n += 1
            if stop_after and n >= stop_after:
                stream.cancel()
                break
    except grpc.RpcError as e:
        if e.code() != grpc.StatusCode.CANCELLED:
            raise
    r.t1 = time.time()
    return r


def png(color: tuple[int, int, int]) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buf, "PNG")
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--socket", required=True, help="Unix socket of the adapter")
    ap.add_argument("--startup-timeout", type=float, default=900)
    ap.add_argument("--vision", action="store_true", help="also send an image (the model must report vision)")
    ap.add_argument("--shutdown", action="store_true", help="finish with Shutdown and check the adapter goes away")
    ap.add_argument("--long-tokens", type=int, default=2000, help="max_tokens of the generation that is cancelled")
    a = ap.parse_args()

    ch = grpc.insecure_channel(f"unix:{a.socket}")
    eng, llm = engine_pb2_grpc.EngineStub(ch), llm_pb2_grpc.LlmStub(ch)

    t0, h = time.time(), None
    while time.time() - t0 < a.startup_timeout:
        try:
            h = eng.Health(engine_pb2.HealthRequest(), timeout=5)
            if h.state in (engine_pb2.ENGINE_STATE_READY, engine_pb2.ENGINE_STATE_FAILED):
                break
        except grpc.RpcError:
            pass
        time.sleep(1)
    ready = h is not None and h.state == engine_pb2.ENGINE_STATE_READY
    check("health READY", ready, f"{time.time() - t0:.0f} s, state={engine_pb2.EngineState.Name(h.state) if h else 'none'}"
          + (f" ({h.message})" if h and h.message else "")
          + "".join(f", gpu{g.index}={g.vram_used_bytes / 2**20:.0f} MiB" for g in (h.gpus if h else [])))
    if not ready:
        return 1
    time.sleep(12)  # the adapters refresh the VRAM figures every 5 s
    h = eng.Health(engine_pb2.HealthRequest(), timeout=5)
    d = eng.Describe(engine_pb2.DescribeRequest(), timeout=10)
    check("describe", bool(d.id) and "generate" in d.capabilities,
          f"id={d.id} version={d.version} caps={list(d.capabilities)} models={[(m.id, m.vram_bytes >> 20) for m in d.models]}")
    check("vram reported", bool(h.gpus) and all(g.vram_used_bytes > 0 for g in h.gpus) and all(m.vram_bytes > 0 for m in d.models),
          ", ".join(f"gpu{g.index}={g.vram_used_bytes >> 20} MiB" for g in h.gpus) + f", models={[(m.id, m.vram_bytes >> 20) for m in d.models]}")
    models = llm.ListModels(llm_pb2.ListModelsRequest(), timeout=10).models
    check("list models", len(models) >= 1, "; ".join(f"{m.id} ctx={m.context_length} vision={m.vision} tools={m.tools} "
                                                      f"reasoning={m.reasoning}" for m in models))
    if not models:
        return 1
    model = models[0].id

    n = llm.CountTokens(llm_pb2.CountTokensRequest(model=model, messages=[user("Bonjour, comment vas-tu ?")]),
                        timeout=30).tokens
    check("count tokens", 3 <= n <= 60, f"{n} tokens")

    r = generate(llm, model, [user("Bonjour, réponds en une phrase.")], max_tokens=600)
    ok = r.finish is not None and r.finish.reason in (llm_pb2.FINISH_REASON_STOP, llm_pb2.FINISH_REASON_LENGTH)
    check("generate simple", bool(ok and r.text.strip()), f"{r.tok_s:.1f} tok/s, ttft {r.first - r.t0:.1f} s, "
          f"{r.finish.usage.prompt_tokens}+{r.finish.usage.completion_tokens} tokens, finish={r.reason}, "
          f"text={r.text.strip()[:120]!r}")

    r = generate(llm, model, [user("Écris un texte d'environ 250 mots sur la mer.")], max_tokens=450,
                 reasoning_effort="none")
    check("throughput", r.tok_s > 5, f"{r.tok_s:.1f} tok/s over {r.finish.usage.completion_tokens if r.finish else 0} tokens")

    weather = llm_pb2.Tool(name="get_weather", description="Current weather of a city", parameters_json=json.dumps(
        {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}))
    r = generate(llm, model, [user("Quel temps fait-il à Paris ? Utilise l'outil get_weather.")], tools=[weather],
                 max_tokens=800)
    call = next(iter(r.calls.values()), None)
    args_ok = False
    try:
        args_ok = call is not None and "paris" in json.loads(call["args"]).get("city", "").lower()
    except ValueError:
        pass
    check("generate with tool", bool(call and call["name"] == "get_weather" and args_ok
                                     and r.reason == "FINISH_REASON_TOOL_CALLS"), f"call={call} finish={r.reason}")

    r = generate(llm, model, [user("Combien font 17 fois 23 ? Réfléchis puis donne le résultat.")],
                 reasoning_effort="high", max_tokens=2000)
    check("generate reasoning_effort=high", bool(r.reasoning.strip()) and bool(r.text.strip()),
          f"{len(r.reasoning)} reasoning chars, answer={r.text.strip()[:80]!r}, {r.tok_s:.1f} tok/s, finish={r.reason}")

    generate(llm, model, [user("Raconte une très longue histoire de plusieurs milliers de mots.")], stop_after=40,
             max_tokens=a.long_tokens)
    t_cancel, again = time.time(), None
    while time.time() - t_cancel < 120:
        try:
            again = generate(llm, model, [user("Dis simplement : prêt.")], max_tokens=200)
            if again.text.strip():
                break
        except grpc.RpcError as e:
            if e.code() != grpc.StatusCode.UNAVAILABLE:
                raise
        time.sleep(1)
    h = eng.Health(engine_pb2.HealthRequest(), timeout=5)
    check("cancel mid-generation", bool(again and again.text.strip()) and h.state == engine_pb2.ENGINE_STATE_READY,
          f"serves again after {time.time() - t_cancel:.1f} s, state={engine_pb2.EngineState.Name(h.state)}")

    if a.vision:
        try:
            r = generate(llm, model, [user("Quelle est la couleur de cette image ? Réponds en un mot.",
                                           png((220, 20, 20)))], max_tokens=600)
            check("generate with image", "rouge" in r.text.lower() or "red" in r.text.lower(),
                  f"{r.tok_s:.1f} tok/s, text={r.text.strip()[:100]!r}")
        except grpc.RpcError as e:
            check("generate with image", False, f"{e.code().name}: {e.details()}")

    if a.shutdown:
        eng.Shutdown(engine_pb2.ShutdownRequest(grace_seconds=10), timeout=30)
        t, gone = time.time(), False
        while time.time() - t < 90 and not gone:
            try:
                eng.Health(engine_pb2.HealthRequest(), timeout=2)
                time.sleep(0.5)
            except grpc.RpcError:
                gone = True
        check("shutdown", gone, f"adapter gone after {time.time() - t:.1f} s")

    print(f"{len(FAILURES)} failure(s)" + (f": {FAILURES}" if FAILURES else ""))
    return len(FAILURES)


if __name__ == "__main__":
    sys.exit(main())
