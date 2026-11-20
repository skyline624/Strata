"""Mapping of a GenerateRequest to a Plan: defaults, view names, units, refusals (no GPU, no torch)."""

import math

import pytest
from serveur_ia_engine.proto.model3d.v1 import model3d_pb2

from serveur_ia_model3d.plan import build_plan, check_files


def request(tmp_path, **kw):
    kw.setdefault("image_path", str(tmp_path / "face.png"))
    kw.setdefault("output_path", str(tmp_path / "out" / "model.glb"))
    kw.setdefault("pipeline_type", "1536_cascade")
    kw.setdefault("texture_size", 4096)
    kw.setdefault("faces", 1_000_000)
    kw.setdefault("seed", 42)
    return model3d_pb2.GenerateRequest(**kw)


def test_a_bare_request_takes_the_defaults_of_pixal3d(tmp_path):
    plan = build_plan(request(tmp_path))
    assert plan.kind == "single" and plan.views == ()
    assert plan.structure == {"steps": 12, "guidance_strength": 7.5}
    assert plan.shape == {"steps": 12, "guidance_strength": 7.5}
    assert plan.texture == {"steps": 12, "guidance_strength": 1.0}
    assert plan.fov_radians is None
    assert (plan.pipeline_type, plan.seed, plan.texture_size, plan.faces) == ("1536_cascade", 42, 4096, 1_000_000)


def test_stage_settings_are_passed_as_the_sampler_takes_them(tmp_path):
    plan = build_plan(request(tmp_path, shape=model3d_pb2.StageSettings(steps=20, guidance=5.0), remove_background=True))
    assert plan.shape == {"steps": 20, "guidance_strength": 5.0}
    assert plan.structure["steps"] == 12  # a stage that is not sent keeps the default
    assert plan.remove_background


def test_side_views_keep_their_french_names_in_orbit_order(tmp_path):
    plan = build_plan(request(tmp_path, views={"droite": "/r.png", "gauche": "/l.png"}))
    assert plan.kind == "mv"
    assert [name for name, _ in plan.views] == ["gauche", "droite"]


def test_fov_is_given_in_degrees_and_used_in_radians(tmp_path):
    plan = build_plan(request(tmp_path, fov_degrees=60.0))
    assert math.isclose(plan.fov_radians, math.pi / 3)


@pytest.mark.parametrize("change", [
    {"pipeline_type": "512"},
    {"pipeline_type": ""},
    {"texture_size": 512},
    {"faces": 10},
    {"faces": 5_000_000},
    {"views": {"dessus": "/t.png"}},
    {"views": {"face": "/t.png"}},
    {"fov_degrees": 0.0},
    {"fov_degrees": 200.0},
    {"shape": model3d_pb2.StageSettings(steps=0, guidance=7.5)},
    {"shape": model3d_pb2.StageSettings(steps=101, guidance=7.5)},
    {"texture": model3d_pb2.StageSettings(steps=12, guidance=-1.0)},
    {"texture": model3d_pb2.StageSettings(steps=12, guidance=float("nan"))},
    {"image_path": ""},
    {"output_path": ""},
])
def test_a_bad_request_is_a_value_error(tmp_path, change):
    with pytest.raises(ValueError):
        build_plan(request(tmp_path, **change))


def test_check_files_wants_the_images_and_the_output_folder(tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="image not found"):
        check_files(build_plan(request(tmp_path)))
    (tmp_path / "face.png").write_bytes(b"x")
    check_files(build_plan(request(tmp_path)))
    with pytest.raises(ValueError, match="image not found"):
        check_files(build_plan(request(tmp_path, views={"gauche": str(tmp_path / "left.png")})))
    with pytest.raises(ValueError, match="output folder"):
        check_files(build_plan(request(tmp_path, output_path=str(tmp_path / "nope" / "m.glb"))))
