"""Job progress / cancel and the gRPC service, with a stub engine (no GPU, no weights)."""

import threading
import time
from concurrent import futures

import grpc
import pytest
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.engine.v1 import engine_pb2
from serveur_ia_engine.proto.video.v1 import video_pb2, video_pb2_grpc

from serveur_ia_diffsynth.errors import status_for
from serveur_ia_diffsynth.jobs import Cancelled, Job
from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_video.engine_base import GenerationOutput
from serveur_ia_video.h3 import H3Engine
from serveur_ia_video.ltx import LtxEngine
from serveur_ia_video.service import VideoService

# --- Job: stage events and cooperative cancel, with a stubbed DiffSynth pipeline -------------------------------------


class StubPipeline:
    """Calls `progress_bar_cmd` like DiffSynth: it wraps the loop over the denoising steps."""

    def __init__(self, steps: int) -> None:
        self.steps, self.ran = steps, 0

    def __call__(self, progress_bar_cmd):
        for _ in progress_bar_cmd(range(self.steps)):
            self.ran += 1
        return "video"


def make_job(tmp_path, cancelled=lambda: False):
    from serveur_ia_video.plan import build_plan

    plan = build_plan(video_pb2.VideoRequest(prompt="x", output_path=str(tmp_path / "o.mp4")), "h3")
    events = []
    return Job(plan, lambda d, t, s: events.append((d, t, s)), cancelled), events


def test_stages_and_steps_are_reported_in_order(tmp_path):
    job, events = make_job(tmp_path)
    with job.stage("encode"):
        pass
    job.enter("denoise", 3)
    pipe = StubPipeline(3)
    pipe(job.steps(3, on_last=lambda: job.enter("decode")))
    job.leave()
    with job.stage("mux"):
        pass
    assert events == [
        (0, 1, "encode"), (1, 1, "encode"),
        (0, 3, "denoise"), (1, 3, "denoise"), (2, 3, "denoise"), (3, 3, "denoise"), (3, 3, "denoise"),
        (0, 1, "decode"), (1, 1, "decode"),
        (0, 1, "mux"), (1, 1, "mux"),
    ]
    assert set(job.metrics["stages_s"]) == {"encode", "denoise", "decode", "mux"}


def test_cancel_stops_between_steps_and_does_not_report_the_stage_complete(tmp_path):
    flag = threading.Event()
    job, events = make_job(tmp_path, flag.is_set)
    job.enter("denoise", 10)
    pipe = StubPipeline(10)
    original = job.report

    def report(done, total, stage):
        original(done, total, stage)
        if done == 3:
            flag.set()

    job.report = report
    with pytest.raises(Cancelled):
        pipe(job.steps(10))
    assert pipe.ran == 3  # the step that was running finished, the next one never started
    assert events[-1] == (3, 10, "denoise")
    job.abort()
    assert (10, 10, "denoise") not in events


def test_a_stage_checks_for_cancel_before_it_starts(tmp_path):
    job, events = make_job(tmp_path, lambda: True)
    with pytest.raises(Cancelled), job.stage("encode"):
        pass
    assert events == []


def test_a_failing_stage_is_timed_but_not_reported_complete(tmp_path):
    job, events = make_job(tmp_path)
    with pytest.raises(RuntimeError), job.stage("encode"):
        raise RuntimeError("boom")
    assert events == [(0, 1, "encode")] and "encode" in job.metrics["stages_s"]


def test_two_pass_counter_is_shared(tmp_path):
    job, events = make_job(tmp_path)
    job.enter("denoise", 11)
    wrap = job.steps(11)
    StubPipeline(8)(wrap)
    StubPipeline(3)(wrap)
    assert [e[0] for e in events if e[2] == "denoise"][-4:] == [8, 9, 10, 11]


# --- ListModels (engines are importable without torch) --------------------------------------------------------------


def test_models_describe_modes_grid_turbo_and_loras():
    (h3,) = H3Engine(ModelPaths()).models()
    assert (h3.id, h3.frame_grid, h3.default_fps, h3.turbo, h3.loras) == ("minimax-h3", "17n+5", 24, True, True)
    assert video_pb2.VIDEO_MODE_REFERENCES in h3.modes and len(h3.modes) == 4
    (ltx,) = LtxEngine(ModelPaths()).models()
    assert (ltx.id, ltx.frame_grid, ltx.turbo, ltx.loras) == ("ltx-2.5", "8n+1", False, True)
    assert video_pb2.VIDEO_MODE_REFERENCES not in ltx.modes


def test_bad_placement_setting_is_refused():
    with pytest.raises(ValueError, match="SERVEURIA_VIDEO_PLACEMENT"):
        H3Engine(ModelPaths(), placement="nope")
    with pytest.raises(ValueError, match="SERVEURIA_VIDEO_PLACEMENT"):
        LtxEngine(ModelPaths(), placement="tensoriel")


def test_status_mapping():
    assert status_for(ValueError("x"))[0] == grpc.StatusCode.INVALID_ARGUMENT
    assert status_for(FileNotFoundError("x"))[0] == grpc.StatusCode.FAILED_PRECONDITION
    assert status_for(MemoryError("x"))[0] == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert status_for(RuntimeError("x"))[0] == grpc.StatusCode.INTERNAL
    oom = type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
    assert status_for(oom)[0] == grpc.StatusCode.RESOURCE_EXHAUSTED


# --- gRPC service ---------------------------------------------------------------------------------------------------


class StubEngine:
    family = "ltx"
    model_ids = ("ltx-2.5",)

    def __init__(self, steps=5, delay=0.0, fail=None, gate=None):
        self.steps, self.delay, self.fail, self.gate = steps, delay, fail, gate
        self.finished = threading.Event()
        self.cancelled = False
        self.calls = 0

    def load(self):
        pass

    def loaded_models(self):
        return [("ltx-2.5", 0)]

    def models(self):
        return LtxEngine(ModelPaths()).models()

    def generate(self, job):
        self.calls += 1
        try:
            if self.fail:
                raise self.fail
            if self.gate:
                self.gate.wait(10)
            job.enter("denoise", self.steps)
            for step in range(self.steps):
                time.sleep(self.delay)
                job.report(step + 1, self.steps, "denoise")
                job.check()
            job.leave()
            with job.stage("mux"):
                job.plan.output_path.write_bytes(b"mp4")
            return GenerationOutput(job.plan.width, job.plan.height, job.plan.output_frames, 24, job.plan.seed, {"ok": 1})
        except Cancelled:
            self.cancelled = True
            raise
        finally:
            self.finished.set()


@pytest.fixture
def served(tmp_path):
    started = []

    def start(engine, ready=True):
        state = StateTracker()
        service = VideoService(engine, state)
        if ready:
            service.load()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        video_pb2_grpc.add_VideoServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        started.append((server, channel))
        return video_pb2_grpc.VideoStub(channel), state, service

    yield start
    for server, channel in started:
        channel.close()
        server.stop(0)


def req(tmp_path, **kw):
    return video_pb2.VideoRequest(prompt="a lighthouse", output_path=str(tmp_path / "out.mp4"), frames=17, seed=7, **kw)


def test_generate_streams_progress_then_the_result(served, tmp_path):
    stub, state, _ = served(StubEngine(steps=4))
    events = list(stub.Generate(req(tmp_path)))
    progress = [(e.progress.done, e.progress.total, e.progress.stage) for e in events if e.HasField("progress")]
    assert progress[:5] == [(0, 4, "denoise"), (1, 4, "denoise"), (2, 4, "denoise"), (3, 4, "denoise"), (4, 4, "denoise")]
    assert ("mux" in {p[2] for p in progress})
    result = events[-1].result
    assert events[-1].HasField("result")
    assert (result.frames, result.fps, result.seed, result.width, result.height) == (17, 24, 7, 768, 512)
    assert result.output_path == str(tmp_path / "out.mp4") and (tmp_path / "out.mp4").read_bytes() == b"mp4"
    assert result.duration_seconds == pytest.approx(17 / 24)
    assert '"ok": 1' in result.metrics_json
    assert state.state == engine_pb2.ENGINE_STATE_READY


def test_client_cancel_stops_the_engine_between_steps_and_frees_it(served, tmp_path):
    engine = StubEngine(steps=200, delay=0.02)
    stub, state, _ = served(engine)
    call = stub.Generate(req(tmp_path))
    first = next(call)
    assert first.HasField("progress")
    call.cancel()
    assert engine.finished.wait(5) and engine.cancelled
    deadline = time.time() + 5
    while state.state != engine_pb2.ENGINE_STATE_READY and time.time() < deadline:
        time.sleep(0.02)
    assert state.state == engine_pb2.ENGINE_STATE_READY
    # the engine is usable again
    engine.steps, engine.delay = 2, 0
    assert list(stub.Generate(req(tmp_path)))[-1].HasField("result")


def test_one_generation_at_a_time(served, tmp_path):
    gate = threading.Event()
    engine = StubEngine(steps=1, gate=gate)
    stub, state, _ = served(engine)
    first = stub.Generate(req(tmp_path))
    deadline = time.time() + 5
    while state.state != engine_pb2.ENGINE_STATE_BUSY and time.time() < deadline:
        time.sleep(0.02)
    with pytest.raises(grpc.RpcError) as busy:
        list(stub.Generate(req(tmp_path)))
    assert busy.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    gate.set()
    assert list(first)[-1].HasField("result")
    assert engine.calls == 1


def test_invalid_request_is_invalid_argument_and_never_reaches_the_engine(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(video_pb2.VideoRequest(prompt="", output_path=str(tmp_path / "o.mp4"))))
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT and "prompt" in error.value.details()
    with pytest.raises(grpc.RpcError) as missing:
        list(stub.Generate(req(tmp_path, first_frame_path=str(tmp_path / "nope.png"))))
    assert missing.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    with pytest.raises(grpc.RpcError) as previous:
        list(stub.Generate(req(tmp_path, continue_from_path=str(tmp_path / "nope.mp4"))))
    assert previous.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert engine.calls == 0


def test_engine_failure_maps_to_a_status_and_the_engine_stays_ready(served, tmp_path):
    engine = StubEngine(fail=RuntimeError("kernel exploded"))
    stub, state, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.Generate(req(tmp_path)))
    assert error.value.code() == grpc.StatusCode.INTERNAL and "kernel exploded" in error.value.details()
    deadline = time.time() + 5
    while state.state != engine_pb2.ENGINE_STATE_READY and time.time() < deadline:
        time.sleep(0.02)
    assert state.state == engine_pb2.ENGINE_STATE_READY
    engine.fail = ValueError("this LoRA matches no layer")
    with pytest.raises(grpc.RpcError) as bad:
        list(stub.Generate(req(tmp_path)))
    assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_not_ready_is_unavailable_and_a_failed_load_is_reported(served, tmp_path):
    stub, state, _ = served(StubEngine(), ready=False)
    assert state.state == engine_pb2.ENGINE_STATE_STARTING
    with pytest.raises(grpc.RpcError) as starting:
        list(stub.Generate(req(tmp_path)))
    assert starting.value.code() == grpc.StatusCode.UNAVAILABLE
    assert len(stub.ListModels(video_pb2.ListVideoModelsRequest()).models) == 1

    broken = StubEngine()
    broken.load = lambda: (_ for _ in ()).throw(FileNotFoundError("a.safetensors (model m) is not on disk"))
    stub2, state2, service2 = served(broken, ready=False)
    service2.load()
    assert state2.state == engine_pb2.ENGINE_STATE_FAILED
    assert "not on disk" in state2.report().message
    with pytest.raises(grpc.RpcError) as failed:
        list(stub2.Generate(req(tmp_path)))
    assert failed.value.code() == grpc.StatusCode.FAILED_PRECONDITION


def test_load_flips_to_ready_and_describes_the_models(served):
    _, state, _ = served(StubEngine())
    assert state.state == engine_pb2.ENGINE_STATE_READY
    assert [m.id for m in state.models()] == ["ltx-2.5"]
