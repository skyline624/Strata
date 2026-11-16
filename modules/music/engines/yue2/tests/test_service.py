"""The gRPC service with a fake pipeline (no GPU, no weights): the four stages, result, cancel, busy, errors.

The fake pipeline opens the same bars as DiffSynth's YuE2Pipeline (same descriptions, same loop shapes) on the real
`Bars`, so the stage names and counts that reach the client are the ones the real engine produces."""

import json
import threading
import time
from concurrent import futures

import grpc
import numpy as np
import pytest
import soundfile
from serveur_ia_diffsynth.jobs import Cancelled
from serveur_ia_engine import StateTracker
from serveur_ia_engine.proto.engine.v1 import engine_pb2
from serveur_ia_engine.proto.music.v1 import music_pb2, music_pb2_grpc

from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_music.engine_base import ScoreOutput, SongOutput
from serveur_ia_music.progress import Bars
from serveur_ia_music.service import MusicService
from serveur_ia_music.yue2 import SAMPLE_RATE, Yue2Engine, check_audio, write_wav

LYRICS = "[Verse]\nWalking home\n\n[Chorus]\nTake me back"
ABC = "X:1\nT:Neon rain\nM:4/4\nK:D\n\"D\"D2 F2 A2 d2|"


class FakePipeline:
    """What DiffSynth's YuE2Pipeline does to its `progress_bar_cmd`, with sleeps instead of kernels."""

    def __init__(self, bars, delay, tokens=40, steps=6, chunks=2, tiles=3):
        self.bars, self.delay, self.tokens, self.steps, self.chunks, self.tiles = bars, delay, tokens, steps, chunks, tiles

    def _tokens(self, desc, budget):
        for step in self.bars(range(budget), desc=desc, unit=" token"):
            time.sleep(self.delay)
            if step + 1 == self.tokens:  # end-of-sequence
                break

    def plan(self):
        self._tokens("Generating abc tokens", 4096)
        return ABC

    def song(self, abc):
        if abc is None:
            self._tokens("Generating abc tokens", 4096)
        self._tokens("Generating semantic tokens", 9000)
        for chunk in range(self.chunks):
            for _ in self.bars(np.arange(self.steps), desc=f"Synthesizing audio ({chunk + 1}/{self.chunks})", unit="step"):
                time.sleep(self.delay)
        decode = self.bars(total=self.tiles, desc="Decoding audio", unit="chunk")
        for _ in range(self.tiles):
            decode.update(1)
        decode.close()
        return np.full((2, SAMPLE_RATE * 2), 0.1, dtype=np.float32), abc or ABC


class StubEngine:
    family = "yue2"
    model_ids = ("yue2-3b",)

    def __init__(self, delay=0.0, fail=None, gate=None):
        self.delay, self.fail, self.gate = delay, fail, gate
        self.finished = threading.Event()
        self.cancelled = False
        self.calls = 0
        self.plans = []

    def load(self):
        pass

    def loaded_models(self):
        return [("yue2-3b", 0)]

    def models(self):
        return Yue2Engine(ModelPaths()).models()

    def generate(self, job):
        self.calls += 1
        plan = job.plan
        self.plans.append(plan)
        try:
            if self.fail:
                raise self.fail
            if self.gate:
                self.gate.wait(10)
            pipe = FakePipeline(Bars(job), self.delay)
            if plan.score_only:
                abc = pipe.plan()
                job.leave()
                return ScoreOutput(abc, plan.seed, {"ok": 1})
            audio, abc = pipe.song(plan.abc)
            job.leave()
            check_audio(audio)
            write_wav(audio, plan.output_path)
            return SongOutput(str(plan.output_path), 2.0, plan.seed, abc, {"ok": 1, "warnings": list(plan.warnings)})
        except Cancelled:
            self.cancelled = True
            job.abort()
            raise
        finally:
            self.finished.set()


@pytest.fixture
def served():
    started = []

    def start(engine, ready=True):
        state = StateTracker()
        service = MusicService(engine, state)
        if ready:
            service.load()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        music_pb2_grpc.add_MusicServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        started.append((server, channel))
        return music_pb2_grpc.MusicStub(channel), state, service

    yield start
    for server, channel in started:
        channel.close()
        server.stop(0)


def song(tmp_path, **kw):
    kw.setdefault("seed", 7)
    return music_pb2.SongRequest(style="indie pop", lyrics=LYRICS, output_path=str(tmp_path / "song.wav"), **kw)


def score(**kw):
    kw.setdefault("seed", 7)
    return music_pb2.ScoreRequest(style="indie pop", lyrics=LYRICS, **kw)


def wait_for(state, wanted, seconds=5):
    deadline = time.time() + seconds
    while state.state != wanted and time.time() < deadline:
        time.sleep(0.02)
    return state.state == wanted


def test_song_streams_the_four_stages_then_the_result(served, tmp_path):
    stub, state, _ = served(StubEngine())
    events = list(stub.GenerateSong(song(tmp_path)))
    kinds = [e.WhichOneof("event") for e in events]
    assert kinds[-1] == "result" and kinds.count("result") == 1
    progress = [(e.progress.stage, e.progress.done, e.progress.total) for e in events if e.HasField("progress")]
    order = []
    for stage, *_ in progress:
        if stage not in order:
            order.append(stage)
    assert order == ["abc", "tokens", "synthesis", "decode"]
    assert ("abc", 0, 4096) in progress and ("abc", 4096, 4096) in progress  # closed complete when the next stage opens
    assert ("synthesis", 0, 12) in progress and ("synthesis", 12, 12) in progress  # 6 steps x 2 chunks, one stage
    assert ("decode", 3, 3) in progress
    result = events[-1].result
    assert (result.output_path, result.seed, result.duration_seconds) == (str(tmp_path / "song.wav"), 7, 2.0)
    assert result.abc_score == ABC
    assert json.loads(result.metrics_json)["ok"] == 1
    info = soundfile.info(tmp_path / "song.wav")
    assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_16")
    assert state.state == engine_pb2.ENGINE_STATE_READY


def test_a_given_score_skips_the_abc_stage_and_comes_back(served, tmp_path):
    stub, _, _ = served(StubEngine())
    events = list(stub.GenerateSong(song(tmp_path, abc_score="X:1\nK:C")))
    stages = {e.progress.stage for e in events if e.HasField("progress")}
    assert stages == {"tokens", "synthesis", "decode"}
    assert events[-1].result.abc_score == "X:1\nK:C"


def test_score_streams_the_abc_stage_only(served):
    engine = StubEngine()
    stub, _, _ = served(engine)
    events = list(stub.GenerateScore(score(chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_MELODY)))
    assert {e.progress.stage for e in events if e.HasField("progress")} == {"abc"}
    result = events[-1].result
    assert (result.abc_score, result.seed) == (ABC, 7)
    (plan,) = engine.plans
    assert plan.score_only and plan.cot == "melody"


def test_the_engine_receives_the_validated_plan(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    list(stub.GenerateSong(song(tmp_path, steps=50, cfg=2.0, chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_MELODY)))
    (plan,) = engine.plans
    assert (plan.steps, plan.cfg, plan.cot, plan.seed, plan.lyrics) == (50, 2.0, "melody", 7, LYRICS)


def test_list_models(served):
    stub, _, _ = served(StubEngine())
    (model,) = stub.ListModels(music_pb2.ListMusicModelsRequest()).models
    assert (model.id, list(model.languages), model.max_seconds) == ("yue2-3b", ["en", "zh"], 360)


@pytest.mark.parametrize("rpc, request_of", [("GenerateSong", lambda tmp: song(tmp)), ("GenerateScore", lambda tmp: score())])
def test_client_cancel_stops_the_engine_between_tokens_and_frees_it(served, tmp_path, rpc, request_of):
    engine = StubEngine(delay=0.01)
    stub, state, _ = served(engine)
    call = getattr(stub, rpc)(request_of(tmp_path))
    assert next(call).HasField("progress")
    call.cancel()
    assert engine.finished.wait(10) and engine.cancelled
    assert wait_for(state, engine_pb2.ENGINE_STATE_READY)
    assert not (tmp_path / "song.wav").exists() and not list(tmp_path.glob(".*"))
    engine.delay = 0  # the engine is usable again
    assert list(getattr(stub, rpc)(request_of(tmp_path)))[-1].HasField("result")


def test_one_generation_at_a_time(served, tmp_path):
    gate = threading.Event()
    engine = StubEngine(gate=gate)
    stub, state, _ = served(engine)
    first = stub.GenerateSong(song(tmp_path))
    assert wait_for(state, engine_pb2.ENGINE_STATE_BUSY)
    for call in (lambda: stub.GenerateSong(song(tmp_path)), lambda: stub.GenerateScore(score())):  # both RPCs share the lock
        with pytest.raises(grpc.RpcError) as busy:
            list(call())
        assert busy.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    gate.set()
    assert list(first)[-1].HasField("result")
    assert engine.calls == 1


def test_invalid_requests_are_invalid_argument_and_never_reach_the_engine(served, tmp_path):
    engine = StubEngine()
    stub, _, _ = served(engine)
    bad_songs = [
        (music_pb2.SongRequest(style="", lyrics=LYRICS, output_path=str(tmp_path / "s.wav")), "style is empty"),
        (song(tmp_path, steps=2), "steps must be between"),
        (song(tmp_path, cfg=5), "cfg must be between"),
        (song(tmp_path, abc_score="X:1", chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_OFF), "cannot guide"),
        (music_pb2.SongRequest(style="pop", lyrics="no tag", output_path=str(tmp_path / "s.wav")), "section tag"),
        (music_pb2.SongRequest(style="pop", lyrics=LYRICS, output_path=str(tmp_path / "missing" / "s.wav")), "output folder"),
    ]
    for request, text in bad_songs:
        with pytest.raises(grpc.RpcError) as error:
            list(stub.GenerateSong(request))
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT and text in error.value.details()
    with pytest.raises(grpc.RpcError) as error:
        list(stub.GenerateScore(score(chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_OFF)))
    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT and "no score" in error.value.details()
    assert engine.calls == 0


def test_engine_failure_maps_to_a_status_and_the_engine_stays_ready(served, tmp_path):
    engine = StubEngine(fail=RuntimeError("kernel exploded"))
    stub, state, _ = served(engine)
    with pytest.raises(grpc.RpcError) as error:
        list(stub.GenerateSong(song(tmp_path)))
    assert error.value.code() == grpc.StatusCode.INTERNAL and "kernel exploded" in error.value.details()
    assert wait_for(state, engine_pb2.ENGINE_STATE_READY)
    engine.fail = ValueError("style, lyrics and score need 30000 tokens, the YuE2 context holds 24576: shorten them")
    with pytest.raises(grpc.RpcError) as bad:
        list(stub.GenerateSong(song(tmp_path)))
    assert bad.value.code() == grpc.StatusCode.INVALID_ARGUMENT and "shorten" in bad.value.details()
    engine.fail = type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")
    with pytest.raises(grpc.RpcError) as oom:
        list(stub.GenerateScore(score()))
    assert oom.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED


def test_not_ready_is_unavailable_and_a_failed_load_is_reported(served, tmp_path):
    stub, state, _ = served(StubEngine(), ready=False)
    assert state.state == engine_pb2.ENGINE_STATE_STARTING
    for call in (lambda: stub.GenerateSong(song(tmp_path)), lambda: stub.GenerateScore(score())):
        with pytest.raises(grpc.RpcError) as starting:
            list(call())
        assert starting.value.code() == grpc.StatusCode.UNAVAILABLE
    assert len(stub.ListModels(music_pb2.ListMusicModelsRequest()).models) == 1

    broken = StubEngine()
    broken.load = lambda: (_ for _ in ()).throw(FileNotFoundError("model.safetensors (model yue2-vae) is not on disk"))
    stub2, state2, service2 = served(broken, ready=False)
    service2.load()
    assert state2.state == engine_pb2.ENGINE_STATE_FAILED and "not on disk" in state2.report().message
    with pytest.raises(grpc.RpcError) as failed:
        list(stub2.GenerateSong(song(tmp_path)))
    assert failed.value.code() == grpc.StatusCode.FAILED_PRECONDITION


def test_load_flips_to_ready_and_describes_the_models(served):
    _, state, _ = served(StubEngine())
    assert state.state == engine_pb2.ENGINE_STATE_READY
    assert [m.id for m in state.models()] == ["yue2-3b"]
