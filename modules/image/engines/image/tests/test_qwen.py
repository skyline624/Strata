"""Engine decisions that need no GPU: memory estimate, image-to-image schedule, input fitting, PNG writing."""

import sys
from types import SimpleNamespace

import pytest
from serveur_ia_engine.proto.image.v1 import image_pb2

from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_image import qwen
from serveur_ia_image.plan import build_plan


def plan_of(tmp_path, **kw):
    return build_plan(image_pb2.ImageRequest(prompt="x", output_dir=str(tmp_path), **kw))


def test_models_describe_the_capabilities():
    (model,) = qwen.QwenImageEngine(ModelPaths()).models()
    assert (model.id, model.image_to_image, model.loras, model.max_count) == ("qwen-image-2.1", True, True, 8)


def test_dit_working_memory_grows_with_pixels_and_references(tmp_path):
    work = lambda mpx: qwen.DIT_WORK_BASE + int(qwen.DIT_WORK_PER_MPX * mpx)  # noqa: E731
    one_mpx = 1024 * 1024 / 1e6
    assert qwen.dit_work_bytes(plan_of(tmp_path)) == work(one_mpx)  # 1024x1024, no reference
    refs = [image_pb2.Reference(path=str(tmp_path / "a.png"), role="subject")] * 2
    assert qwen.dit_work_bytes(plan_of(tmp_path, references=refs)) == work(3 * one_mpx)  # each reference adds the image's tokens
    assert qwen.dit_work_bytes(plan_of(tmp_path, width=2048, height=2048)) == work(4 * one_mpx)


class FakeTensor:
    def __init__(self, shape):
        self.shape, self.moved = shape, None

    def to(self, **kw):
        self.moved = kw
        return self


class FakeScheduler:
    def __init__(self):
        self.calls = []
        self.timesteps = [900.0, 800.0]

    def set_timesteps(self, steps, **kw):
        self.calls.append((steps, kw))

    def add_noise(self, start, noise, instant):
        return ("noised", start, noise, instant)


def test_image_to_image_starts_the_schedule_at_the_strength_and_noises_the_start_latents():
    scheduler, noise, start = FakeScheduler(), FakeTensor((1, 16, 64, 64)), FakeTensor((1, 16, 64, 64))
    noise.dtype, noise.device = "bf16", "cuda:0"
    out = qwen.start_from(scheduler, 40, 0.8, 64 * 64, start, noise)
    assert scheduler.calls == [(40, {"denoising_strength": 0.8, "dynamic_shift_len": 4096})]
    assert out == ("noised", start, noise, 900.0) and start.moved == {"dtype": "bf16", "device": "cuda:0"}


def test_a_start_image_of_another_size_is_refused():
    with pytest.raises(RuntimeError, match="does not match"):
        qwen.start_from(FakeScheduler(), 40, 0.8, 1, FakeTensor((1, 16, 32, 32)), FakeTensor((1, 16, 64, 64)))


def test_tensor_transfer_accepts_none_a_tensor_or_a_list():
    class T:
        def to(self, device):
            return f"to:{device}"

    assert qwen._to(None, "d") is None
    assert qwen._to(T(), "d") == "to:d" and qwen._to([T(), T()], "d") == ["to:d", "to:d"]


def test_start_image_is_centre_cropped_to_the_size_asked():
    Image = pytest.importorskip("PIL.Image")
    source = Image.new("RGB", (400, 200), (255, 0, 0))
    source.paste((0, 0, 255), (0, 0, 100, 200))  # left quarter blue: cropped away by a square fit
    fitted = qwen.fit_start(source, 64, 64)
    assert fitted.size == (64, 64) and fitted.mode == "RGBA"
    red, _, blue, _ = fitted.getpixel((2, 32))  # Lanczos rings by a level or two
    assert red > 240 and blue < 15


def test_png_keeps_alpha_only_when_the_image_uses_it(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    opaque = Image.new("RGBA", (8, 8), (10, 20, 30, 255))
    qwen.write_png(opaque, tmp_path / "opaque.png")
    with Image.open(tmp_path / "opaque.png") as saved:
        assert saved.mode == "RGB" and saved.size == (8, 8)
    clear = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    qwen.write_png(clear, tmp_path / "clear.png")
    with Image.open(tmp_path / "clear.png") as saved:
        assert saved.mode == "RGBA" and saved.getpixel((0, 0))[3] == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clear.png", "opaque.png"]  # no temp file left


def test_unmount_offloads_the_models_and_never_hides_the_original_error():
    calls = []

    class Pipe:
        def load_models_to_device(self, names):
            calls.append(names)

    class Broken:
        def load_models_to_device(self, names):
            raise RuntimeError("CUDA context is gone")

    qwen.QwenImageEngine._unmount(Pipe())
    qwen.QwenImageEngine._unmount(Broken())  # best effort: no exception out of a finally block
    qwen.QwenImageEngine._unmount(None)
    assert calls == [[]]


def test_second_card_keeps_encoder_and_dit_resident_and_reuses_the_vae():
    gib = qwen.GIB
    resident = {"text_encoder": qwen.Resident(None, 0, 16 * gib), "vae": qwen.Resident(None, 0, gib)}
    assert qwen.choose_placement([7 * gib, 24 * gib], resident, {"dit": 13 * gib}, 5 * gib) == qwen.Placement(1, ())
    resident["dit"] = qwen.Resident(None, 1, 13 * gib)
    assert qwen.choose_placement([7 * gib, 11 * gib], resident, {"vae": gib}, 4 * gib) == qwen.Placement(0, ())
    assert qwen.choose_placement([7 * gib, 11 * gib], resident, {"dit": 13 * gib}, 5 * gib) == qwen.Placement(1, ())


def test_single_card_evicts_only_the_weights_needed_for_room():
    gib = qwen.GIB
    resident = {"text_encoder": qwen.Resident(None, 0, 16 * gib), "vae": qwen.Resident(None, 0, gib)}
    assert qwen.choose_placement([7 * gib], resident, {"dit": 13 * gib}, 5 * gib) == qwen.Placement(0, ("text_encoder",))
    assert qwen.choose_placement([7 * gib], resident, {"dit": 13 * gib}, 15 * gib).streamed

def test_decode_reuses_a_resident_vae_between_requests(monkeypatch):
    loads, active = [], []
    vae = object()

    class Pipeline:
        def __init__(self, **kwargs):
            pass

        def download_and_load_models(self, configs, vram_limit):
            loads.append(configs)
            return SimpleNamespace(fetch_model=lambda name: vae)

        def load_models_to_device(self, names):
            active.append(tuple(names))

        def check_vram_management_state(self):
            return True

    cuda = SimpleNamespace(
        device_count=lambda: 1, mem_get_info=lambda _: (24 * qwen.GIB, 24 * qwen.GIB), set_device=lambda _: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "diffsynth.core", SimpleNamespace(ModelConfig=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "diffsynth.pipelines.qwen_image_21", SimpleNamespace(QwenImage21Pipeline=Pipeline))
    monkeypatch.setattr(qwen, "TEXT_ENCODER_BYTES", 0)
    engine = qwen.QwenImageEngine(ModelPaths())
    engine._weights = {file: file.path for file in (*qwen.catalog.TEXT_ENCODER, qwen.catalog.VAE)}
    job = SimpleNamespace(metrics={})

    first = engine._pipeline(job, "decode", ["vae"])
    engine._unmount(first)
    second = engine._pipeline(job, "decode", ["vae"])

    assert first.vae is second.vae is vae
    assert len(loads) == 1 and active == [("vae",)]
    assert job.metrics["placement"]["decode.vae"]["mode"] == "resident"
