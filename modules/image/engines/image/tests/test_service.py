"""The gRPC service with a stub engine (no GPU, no weights): progress, one event per image, result, cancel, busy, errors."""

import json
import threading
import time
from concurrent import futures

import grpc
import pytest
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.engine.v1 import engine_pb2
from serveur_ia_engine.proto.image.v1 import image_pb2, image_pb2_grpc

from serveur_ia_diffsynth.jobs import Cancelled
from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_image.engine_base import GenerationOutput
from serveur_ia_image.plan import image_name
from serveur_ia_image.qwen import QwenImageEngine
from serveur_ia_image.service import ImageService


class StubEngine:
    """Follows the real engine's reporting: encode, `steps` x `count` denoising steps, then decode + one image each."""

    family = "qwen"
    model_ids = ("qwen-image-2.1",)

    def __init__(self, delay=0.0, fail=None, gate=None, write=True):
        self.delay, self.fail, self.gate, self.write = delay, fail, gate, write
        self.finished = threading.Event()
        self.cancelled = False
        self.calls = 0
        self.plans = []

    def load(self):
        pass

    def loaded_models(self):
        return [("qwen-image-2.1", 0)]

    def models(self):
        return QwenImageEngine(ModelPaths()).models()

    def generate(self, job):
        self.calls += 1
        plan = job.plan
        self.plans.append(plan)
        try:
            if self.fail:
                raise self.fail
            if self.gate:
                self.gate.wait(10)
            with job.stage("encode"):
                pass
            job.enter("denoise", plan.total_steps)
            advance = job.steps(plan.total_steps)
            for _ in range(plan.count):
                for _ in advance(range(plan.steps)):
                    time.sleep(self.delay)
            job.leave()
            images = []
            with job.stage("decode", plan.count):
                for index, seed in enumerate(plan.seeds):
                    path = plan.output_dir / image_name(index, seed)
                    if self.write:
                        path.write_bytes(b"png")
                    image = image_pb2.GeneratedImage(path=str(path), width=plan.width, height=plan.height, seed=seed)
                    images.append(image)
                    job.emit(image_pb2.ImageEvent(image=image))
                    if index + 1 < plan.count:
                        job.report(index + 1, plan.count, "decode")
                        job.check()
            return GenerationOutput(tuple(images), {"ok": 1})
        except Cancelled:
            self.cancelled = True
            raise
        finally:
            self.finished.set()


@pytest.fixture
def served():
    started = []

    def start(engine, ready=True):
        state = StateTracker()
        service = ImageService(engine, state)
        if ready:
            service.load()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        image_pb2_grpc.add_ImageServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        started.append((server, channel))
        return image_pb2_grpc.ImageStub(channel), state, service

    yield start
    for server, channel in started:
        channel.close()
        server.stop(0)


def req(tmp_path, **kw):
    kw.setdefault("seed", 7)
    kw.setdefault("steps", 4)
    return image_pb2.ImageRequest(prompt="a lighthouse", output_dir=str(tmp_path), **kw)


def wait_for(state, wanted, seconds=5):
    deadline = time.time() + seconds
    while state.state != wanted and time.time() < deadline:
        time.sleep(0.02)
    return state.state == wanted


def test_generate_streams_progress_one_event_per_image_then_the_result(served, tmp_path):
    stub, state, _ = served(StubEngine())
    events = list(stub.Generate(req(tmp_path, count=3, width=1000, height=600)))
    kinds = [e.WhichOneof("event") for e in events]
    assert kinds[-1] == "result" and kinds.count("result") == 1 and kinds.count("image") == 3
    progress = [(e.progress.done, e.progress.total, e.progress.stage) for e in events if e.HasField("progress")]
    assert (0, 12, "denoise") in progress and (12, 12, "denoise") in progress  # 4 steps x 3 images, counted over the batch
    assert [p[0] for p in progress if p[2] == "denoise"][:6] == [0, 1, 2, 3, 4, 5]
    # each image is announced while the decode stage is running, in order, and before the result
    images = [e.image for e in events if e.HasField("image")]
    assert [i.seed for i in images] == [7, 8, 9] and all((i.width, i.height) == (992, 608) for i in images)
    first_image = kinds.index("image")
    assert ("decode" in {p[2] for p in progress[: len(progress)]}) and kinds.index("result") > first_image
    result = events[-1].result
    assert [(i.path, i.seed) for i in result.images] == [(i.path, i.seed) for i in images]
    assert all((tmp_path / name).is_file() for name in ("image-01-seed7.png", "image-02-seed8.png", "image-03-seed9.png"))
    assert json.loads(result.metrics_json) == {"ok": 1}
    assert state.state == engine_pb2.ENGINE_STATE_READY


def test_the_engine_receives_the_validated_plan(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    ref = tmp_path / "a.png"
    ref.write_bytes(b"x")
    request = req(tmp_path, references=[image_pb2.Reference(path=str(ref), role="edit")], strength=0.5)
    list(stub.Generate(request))
    (plan,) = engine.plans
    assert plan.start == ref and plan.strength == pytest.approx(0.5) and plan.count == 1 and plan.seed == 7


def test_list_models(served):
    stub, _, _ = served(StubEngine())
    (model,) = stub.ListModels(image_pb2.ListImageModelsRequest()).models
    assert (model.id, model.image_to_image, model.loras, model.max_count) == ("qwen-image-2.1", True, True, 8)


def test_client_cancel_stops_the_engine_between_steps_and_frees_it(served, tmp_path):
    engine = StubEngine(delay=0.02)
    stub, state, _ = served(engine)
    call = stub.Generate(req(tmp_path, steps=100, count=8))
    assert next(call).HasField("progress")
    call.cancel()
    assert engine.finished.wait(10) and engine.cancelled
    assert wait_for(state, engine_pb2.ENGINE_STATE_READY)
    assert not list(tmp_path.glob("image-*.png"))  # cancelled before the decode stage: nothing written
    engine.delay = 0  # the engine is usable again
    assert list(stub.Generate(req(tmp_path)))[-1].HasField("result")


def test_one_generation_at_a_time(served, tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    stub, state, _ = served(engine)
    first = stub.Generate(req(tmp_path))
    assert wait_for(state, engine_pb2.ENGINE_STATE_BUSY)
    with pytest.raises(grpc.RpcError) as busy:
        list(stub.Generate(req(tmp_path)))
    assert busy.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    gate.set()
    assert list(first)[-1].HasField("result")
    assert engine.calls == 1


def test_invalid_request_is_invalid_argument_and_never_reaches_the_engine(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    bad = [
        (image_pb2.ImageRequest(prompt="", output_dir=str(tmp_path)), "prompt"),
        (req(tmp_path, count=9), "at most 8"),
        (req(tmp_path, references=[image_pb2.Reference(path=str(tmp_path / "nope.png"), role="style")]), "file not found"),
        (image_pb2.ImageRequest(prompt="x", output_dir=str(tmp_path / "missing")), "output folder"),
    ]
    for request, text in bad:
        with pytest.raises(grpc.RpcError) as error:
            list(stub.Generate(request))
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT and text in error.value.details()
    assert engine.calls == 0


def test_engine_failure_maps_to_a_status_and_the_engine_stays_ready(served, tmp_path):
    engine = StubEngine(fail=RuntimeError("kernel exploded"))
    stub, state, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(req(tmp_path)))
    assert error.value.code() == grpc.StatusCode.INTERNAL and "kernel exploded" in error.value.details()
    assert wait_for(state, engine_pb2.ENGINE_STATE_READY)
    engine.fail = ValueError("cannot read the image a.png")
    with pytest.raises(grpc.RpcError) as bad:
        list(stub.Generate(req(tmp_path)))
    assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    engine.fail = type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
    with pytest.raises(grpc.RpcError) as oom:
        list(stub.Generate(req(tmp_path)))
    assert oom.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


def test_images_the_client_already_took_do_not_fail_the_result(served, tmp_path):
    # The brain moves each image out of the output folder when its event arrives, so the final result cannot expect them.
    stub, _, _ = served(StubEngine(write=False))
    events = list(stub.Generate(req(tmp_path)))
    assert events[-1].WhichOneof("event") == "result"


def test_not_ready_is_unavailable_and_a_failed_load_is_reported(served, tmp_path):
    stub, state, _ = served(StubEngine(), ready=False)
    assert state.state == engine_pb2.ENGINE_STATE_STARTING
    with pytest.raises(grpc.RpcError) as starting:
        list(stub.Generate(req(tmp_path)))
    assert starting.value.code() == grpc.StatusCode.UNAVAILABLE
    assert len(stub.ListModels(image_pb2.ListImageModelsRequest()).models) == 1

    broken = StubEngine()
    broken.load = lambda: (_ for _ in ()).throw(FileNotFoundError("a.safetensors (model m) is not on disk"))
    stub2, state2, service2 = served(broken, ready=False)
    service2.load()
    assert state2.state == engine_pb2.ENGINE_STATE_FAILED and "not on disk" in state2.report().message
    with pytest.raises(grpc.RpcError) as failed:
        list(stub2.Generate(req(tmp_path)))
    assert failed.value.code() == grpc.StatusCode.FAILED_PRECONDITION


def test_load_flips_to_ready_and_describes_the_models(served):
    _, state, _ = served(StubEngine())
    assert state.state == engine_pb2.ENGINE_STATE_READY
    assert [m.id for m in state.models()] == ["qwen-image-2.1"]
