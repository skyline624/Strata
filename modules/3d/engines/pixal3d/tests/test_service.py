"""The `Model3d` gRPC service over a stub engine (no GPU, no weights): events, result, refusals, OOM, busy, cancel."""

import json
import threading
import time
from concurrent import futures

import grpc
import pytest
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.engine.v1 import engine_pb2
from serveur_ia_engine.proto.model3d.v1 import model3d_pb2, model3d_pb2_grpc

from serveur_ia_model3d.engine import Cancelled
from serveur_ia_model3d.service import OUT_OF_MEMORY, Model3dService


class OutOfMemoryError(RuntimeError):
    """Named like torch.cuda.OutOfMemoryError."""


class StubEngine:
    family = "pixal3d"

    def __init__(self, fail=None, gate=None):
        self.fail, self.gate = fail, gate
        self.plans = []
        self.cancelled = False
        self.started = threading.Event()

    def load(self):
        pass

    def loaded_models(self):
        return [("pixal3d", 42)]

    def gpu_usage(self):
        return [(0, 1), (1, 2)]

    def generate(self, job, plan):
        self.plans.append(plan)
        self.started.set()
        if self.fail:
            raise self.fail
        for i, stage in enumerate(("prepare", "structure", "export")):
            if job.cancelled():
                self.cancelled = True
                raise Cancelled
            job.progress(i, 3, stage)
            if self.gate:
                self.gate.wait(10)
        plan.output_path.write_bytes(b"glb")
        return str(plan.output_path), {"duree_s": 1.5}


@pytest.fixture
def served():
    started = []

    def start(engine, ready=True):
        state = StateTracker()
        service = Model3dService(engine, state)
        if ready:
            service.load()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        model3d_pb2_grpc.add_Model3dServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        started.append((server, channel))
        return model3d_pb2_grpc.Model3dStub(channel), state, service

    yield start
    for server, channel in started:
        channel.close()
        server.stop(0)


def request(tmp_path, **kw):
    (tmp_path / "face.png").write_bytes(b"x")
    kw.setdefault("pipeline_type", "1024_cascade")
    kw.setdefault("texture_size", 4096)
    kw.setdefault("faces", 1_000_000)
    kw.setdefault("seed", 7)
    return model3d_pb2.GenerateRequest(image_path=str(tmp_path / "face.png"), output_path=str(tmp_path / "model.glb"), **kw)


def test_the_stages_stream_then_the_result(served, tmp_path):
    stub, state, _ = served(StubEngine())
    events = list(stub.Generate(request(tmp_path)))
    assert [e.WhichOneof("event") for e in events] == ["progress", "progress", "progress", "result"]
    assert [(e.progress.stage, e.progress.done, e.progress.total) for e in events[:3]] == [
        ("prepare", 0, 3), ("structure", 1, 3), ("export", 2, 3)]
    result = events[-1].result
    assert result.output_path == str(tmp_path / "model.glb")
    assert json.loads(result.stats_json) == {"duree_s": 1.5}
    assert (tmp_path / "model.glb").read_bytes() == b"glb"
    assert state.state == engine_pb2.ENGINE_STATE_READY


def test_the_engine_receives_the_validated_plan(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    list(stub.Generate(request(tmp_path, views={"gauche": str(tmp_path / "face.png")}, fov_degrees=40.0)))
    (plan,) = engine.plans
    assert plan.kind == "mv" and [n for n, _ in plan.views] == ["gauche"]
    assert plan.seed == 7 and round(plan.fov_radians, 4) == round(40 * 3.14159265 / 180, 4)


def test_a_bad_request_is_invalid_argument_and_never_reaches_the_engine(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path, pipeline_type="512")))
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(model3d_pb2.GenerateRequest(image_path=str(tmp_path / "no.png"), output_path=str(tmp_path / "m.glb"),
                                                       pipeline_type="1024_cascade", texture_size=4096, faces=1_000_000)))
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT and "image not found" in error.value.details()
    assert engine.plans == []


def test_a_cuda_out_of_memory_is_resource_exhausted_with_a_french_message(served, tmp_path):
    stub, state, _ = served(StubEngine(fail=OutOfMemoryError("CUDA out of memory")))
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED and error.value.details() == OUT_OF_MEMORY
    assert state.state == engine_pb2.ENGINE_STATE_READY  # the engine stays usable


def test_any_other_failure_is_internal(served, tmp_path):
    stub, _, _ = served(StubEngine(fail=ValueError("boom")))
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.INTERNAL and "boom" in error.value.details()


def test_calls_before_the_load_are_unavailable(served, tmp_path):
    stub, state, _ = served(StubEngine(), ready=False)
    assert state.state == engine_pb2.ENGINE_STATE_STARTING
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.UNAVAILABLE


def test_a_failed_load_reaches_health(served, tmp_path):
    engine = StubEngine()
    engine.load = lambda: (_ for _ in ()).throw(RuntimeError("Pixal3D needs two GPUs, 1 visible"))
    stub, state, _ = served(engine)
    assert state.state == engine_pb2.ENGINE_STATE_FAILED and "two GPUs" in state.report().message
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.FAILED_PRECONDITION


def test_one_generation_at_a_time(served, tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    stub, _, _ = served(engine)
    first = stub.Generate(request(tmp_path))
    thread = threading.Thread(target=lambda: list(first), daemon=True)
    thread.start()
    assert engine.started.wait(5)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED and "already running" in error.value.details()
    gate.set()
    thread.join(5)


def test_cancelling_the_call_stops_the_engine_at_its_next_stage(served, tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    stub, state, _ = served(engine)
    call = stub.Generate(request(tmp_path))
    assert engine.started.wait(5)
    call.cancel()
    time.sleep(0.3)  # let the server see the cancel before the engine moves on
    gate.set()
    deadline = time.time() + 5
    while not engine.cancelled and time.time() < deadline:
        time.sleep(0.02)
    assert engine.cancelled
    deadline = time.time() + 5
    while state.state != engine_pb2.ENGINE_STATE_READY and time.time() < deadline:
        time.sleep(0.02)
    assert state.state == engine_pb2.ENGINE_STATE_READY


def test_a_failure_that_leaves_gpu_memory_behind_exits_after_answering(served, tmp_path, monkeypatch):
    from serveur_ia_model3d import service

    exits = []
    monkeypatch.setattr(service, "_exit", exits.append)
    monkeypatch.setattr(service, "EXIT_DELAY_S", 0.0)
    engine = StubEngine(fail=RuntimeError("CUDA error: out of memory"))
    engine.leaked_mib = lambda: 7000
    stub, _, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(request(tmp_path)))
    assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED  # the caller still gets the answer
    deadline = time.monotonic() + 5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.05)
    assert exits == [70]


def test_a_clean_failure_keeps_the_engine(served, tmp_path, monkeypatch):
    from serveur_ia_model3d import service

    exits = []
    monkeypatch.setattr(service, "_exit", exits.append)
    engine = StubEngine(fail=ValueError("boom"))
    engine.leaked_mib = lambda: 10
    stub, state, _ = served(engine)
    with pytest.raises(grpc.RpcError):
        list(stub.Generate(request(tmp_path)))
    assert state.state == engine_pb2.ENGINE_STATE_READY and exits == []
