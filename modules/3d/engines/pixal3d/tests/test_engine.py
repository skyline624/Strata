"""Pixal3DResident around a fake pixal3d_engine: the stages it reports, the swap of the two pipelines, cancel, the matting switch.
No GPU and no torch; Pillow is needed (the engine opens the images)."""

from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from serveur_ia_model3d.engine import (  # noqa: E402
    FLOW_STAGES, STAGES_MV, STAGES_SINGLE, Cancelled, Config, Job, Pixal3DResident, is_out_of_memory, opaque)
from serveur_ia_model3d.plan import Plan  # noqa: E402

FILES = {"gauche": "left.png", "arriere": "back.png", "droite": "right.png"}


class FakeModel:
    def __init__(self):
        self.device = "cpu"

    def to(self, device):
        self.device = str(device)
        return self


class FakePipe:
    def __init__(self):
        self.models = {key: FakeModel() for key in FLOW_STAGES}


class FakeCuda:
    @staticmethod
    def empty_cache():
        pass


class FakeTorch:
    cuda = FakeCuda


class FakeEngine:
    """The surface of pixal3d_engine.Pixal3DEngine that Pixal3DResident uses; generate() enters on() as the real one does."""

    def __init__(self):
        self.torch = FakeTorch
        self.dev = {"ss": "cuda:0", "s512": "cuda:0", "s1024": "cuda:1", "tex": "cuda:1", "dec": "cuda:0", "aux": "cuda:0"}
        self.pipes = {"single": FakePipe(), "mv": FakePipe()}
        self.calls = []

    @contextmanager
    def on(self, pipe, stage):
        yield self.dev[stage]

    def load_views(self, frames, camera_angle_x=None):
        with self.on(self.pipes["mv"], "aux"):  # BiRefNet on a view without alpha: not a stage of the generation
            pass
        self.calls.append(("load_views", [name for _, _, name in frames], camera_angle_x))
        return "views"

    def generate(self, image, kind, **options):
        self.calls.append(("generate", kind, image is not None, options))
        pipe = self.pipes[kind]
        for stage in ("aux", "ss", "s512", "dec", "s1024", "tex", "dec", "dec")[(1 if kind == "mv" else 0):]:
            with self.on(pipe, stage):
                pass
        return "glb", {"duree_s": 1.0}

    def vram(self):
        return {"0": 100, "1": 200}


def resident(active="single"):
    res = Pixal3DResident(Config.from_env({}), backend=object())
    res._engine = FakeEngine()
    res._active = active
    res._hook_stages()
    for key, model in res._flows(active).items():
        model.to(res._engine.dev[FLOW_STAGES[key]])
    return res


def plan(tmp_path, views=(), **kw):
    for name in ("face.png", *FILES.values()):
        Image.new("RGB", (4, 4), (200, 10, 10)).save(tmp_path / name)
    fields = dict(
        image_path=tmp_path / "face.png", views=tuple((name, tmp_path / FILES[name]) for name in views),
        pipeline_type="1024_cascade", seed=7, structure={"steps": 12, "guidance_strength": 7.5},
        shape={"steps": 12, "guidance_strength": 7.5}, texture={"steps": 12, "guidance_strength": 1.0},
        texture_size=4096, faces=1_000_000, fov_radians=None, remove_background=True, output_path=tmp_path / "model.glb")
    fields.update(kw)
    return Plan(**fields)


def run(res, p, cancelled=lambda: False):
    events = []
    out = res.generate(Job(lambda done, total, stage: events.append((done, total, stage)), cancelled), p)
    return out, events


def test_a_single_image_reports_the_eight_stages(tmp_path):
    res = resident()
    (path, stats), events = run(res, plan(tmp_path))
    assert path == str(tmp_path / "model.glb") and stats == {"duree_s": 1.0}
    assert events == [(i, 8, name) for i, name in enumerate(STAGES_SINGLE)]
    assert res._engine.calls[0][1] == "single"


def test_side_views_report_seven_stages_and_the_matting_is_not_one(tmp_path):
    res = resident(active="mv")
    _, events = run(res, plan(tmp_path, views=("gauche", "droite")))
    assert events == [(i, 7, name) for i, name in enumerate(STAGES_MV)]
    assert res._engine.calls[0] == ("load_views", ["front", "left", "right"], None)  # Pixal3D's names, the main image first
    assert res._engine.calls[1][1] == "mv"


def test_the_options_reach_the_engine_in_its_units(tmp_path):
    res = resident()
    run(res, plan(tmp_path, texture_size=2048, faces=50_000, fov_radians=0.5))
    options = res._engine.calls[0][3]
    assert (options["seed"], options["pipeline_type"], options["texture_size"], options["decimation_target"], options["fov"]) == (
        7, "1024_cascade", 2048, 50_000, 0.5)
    assert options["ss"]["steps"] == 12 and options["tex"]["guidance_strength"] == 1.0
    assert options["glb_path"] == str(tmp_path / "model.glb")


def test_no_fov_means_the_estimate_of_moge(tmp_path):
    res = resident()
    run(res, plan(tmp_path))
    assert res._engine.calls[0][3]["fov"] == -1.0


def test_the_other_pipeline_is_swapped_in_and_the_first_parked_in_ram(tmp_path):
    res = resident(active="single")
    _, events = run(res, plan(tmp_path, views=("gauche",)))
    assert events[0] == (0, 1, "swap")
    assert res._active == "mv"
    assert {m.device for m in res._flows("single").values()} == {"cpu"}
    assert {key: m.device for key, m in res._flows("mv").items()} == {
        "sparse_structure_flow_model": "cuda:0", "shape_slat_flow_model_512": "cuda:0",
        "shape_slat_flow_model_1024": "cuda:1", "tex_slat_flow_model_1024": "cuda:1"}
    _, events = run(res, plan(tmp_path))
    assert events[0] == (0, 1, "swap")
    assert res._active == "single" and {m.device for m in res._flows("mv").values()} == {"cpu"}


def test_the_same_pipeline_twice_does_not_swap(tmp_path):
    res = resident()
    run(res, plan(tmp_path))
    _, events = run(res, plan(tmp_path))
    assert events[0] == (0, 8, "prepare")


def test_a_cancel_stops_at_the_next_stage(tmp_path):
    res = resident()
    seen = []

    def cancelled():
        seen.append(1)
        return len(seen) > 2  # not before the swap check and the first stage

    with pytest.raises(Cancelled):
        run(res, plan(tmp_path), cancelled)
    assert res._job is None and res._stages == ()


def test_without_matting_a_plain_image_gets_one_almost_opaque_pixel_and_a_cutout_is_untouched():
    plain = opaque(Image.new("RGB", (4, 4), (10, 20, 30)))
    assert plain.mode == "RGBA" and plain.getchannel("A").getextrema() == (254, 255)
    cutout = Image.new("RGBA", (4, 4), (10, 20, 30, 0))
    assert opaque(cutout).getchannel("A").getextrema() == (0, 0)


def test_a_cuda_out_of_memory_is_recognised_by_its_class_name_or_its_message():
    class OutOfMemoryError(RuntimeError):
        pass

    class AcceleratorError(RuntimeError):
        pass

    assert is_out_of_memory(OutOfMemoryError("allocation failed"))
    assert is_out_of_memory(AcceleratorError("CUDA error: out of memory"))
    assert not is_out_of_memory(RuntimeError("CUDA error: an illegal memory access was encountered"))


def test_the_config_defaults_to_the_import_folder_of_trellis2():
    cfg = Config.from_env({})
    assert cfg.weights == "/import/studio-modules/trois_d/pixal3d" and cfg.moge == "/import/studio-modules/trois_d/moge-2-vitl/model.pt"
    assert Config.from_env({"PIXAL3D_IMPORT_DIR": "/x"}).dino == "/x/dinov3-vitl16"
    assert Path(Config.from_env({"PIXAL3D_WORK_DIR": "/w"}).work) == Path("/w")


def test_during_a_stage_only_its_models_stay_on_its_card():
    res = resident()
    engine = res._engine
    engine.dev["dec"] = "cuda:1"  # the production placement
    pipe = engine.pipes["single"]
    pipe.models.update(sparse_structure_decoder=FakeModel(), shape_slat_decoder=FakeModel(), tex_slat_decoder=FakeModel())
    for key in ("sparse_structure_decoder", "shape_slat_decoder", "tex_slat_decoder"):
        pipe.models[key].to(engine.dev["ss" if key.startswith("sparse") else "dec"])
    before = {key: model.device for key, model in pipe.models.items()}

    with engine.on(pipe, "tex"):
        inside = {key: model.device for key, model in pipe.models.items()}
    assert inside["tex_slat_flow_model_1024"] == "cuda:1"
    assert inside["shape_slat_flow_model_1024"] == inside["shape_slat_decoder"] == inside["tex_slat_decoder"] == "cpu"
    assert inside["sparse_structure_flow_model"] == inside["shape_slat_flow_model_512"] == "cuda:0"  # other card untouched
    assert {key: model.device for key, model in pipe.models.items()} == before

    with engine.on(pipe, "aux"):  # light stage: nothing moves
        assert {key: model.device for key, model in pipe.models.items()} == before
