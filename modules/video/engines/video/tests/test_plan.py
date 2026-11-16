"""Request mapping and frame-grid rounding (no GPU, no weights)."""

import pytest
from serveur_ia_engine.proto.video.v1 import video_pb2

from serveur_ia_video.plan import (
    H3_GRID, LTX_GRID, Mode, build_plan, check_files, h3_overlap, infer_mode,
)


def request(**kw) -> video_pb2.VideoRequest:
    kw.setdefault("prompt", "a cat on a roof")
    kw.setdefault("output_path", "/tmp/out.mp4")
    return video_pb2.VideoRequest(**kw)


# --- grids -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("asked", "expected"), [(1, 22), (21, 22), (24, 22), (39, 39), (121, 124), (124, 124), (362, 362), (999, 362)])
def test_h3_grid_nearest(asked, expected):
    assert H3_GRID.nearest(asked) == expected
    assert (expected - 5) % 17 == 0


@pytest.mark.parametrize(("asked", "expected"), [(1, 9), (12, 9), (13, 17), (100, 97), (121, 121), (480, 481), (600, 481)])
def test_ltx_grid_nearest(asked, expected):
    assert LTX_GRID.nearest(asked) == expected
    assert (expected - 1) % 8 == 0


def test_grid_labels_and_limits():
    assert (H3_GRID.label, LTX_GRID.label) == ("17n+5", "8n+1")
    assert H3_GRID.max_blocks == 21 and LTX_GRID.max_blocks == 60


def test_grid_at_least_never_drops_frames():
    for asked in range(1, 360):
        assert H3_GRID.at_least(asked) >= asked or H3_GRID.at_least(asked) == 362
    assert H3_GRID.at_least(23) == 39
    assert LTX_GRID.at_least(10) == 17


# --- mapping -----------------------------------------------------------------------------------------------------------


def test_defaults_h3():
    plan = build_plan(request(), "h3")
    assert (plan.model, plan.mode) == ("minimax-h3", Mode.VIDEO_MODE_TEXT)
    assert (plan.width, plan.height, plan.fps) == (768, 512, 24)
    assert plan.rendered_frames == 124 and plan.overlap == 0 and plan.output_frames == 124
    assert plan.steps == 30 and plan.guidance == 1.0 and not plan.turbo and not plan.uses_ref2va
    assert 0 <= plan.seed <= 0xFFFFFFFF


def test_defaults_ltx():
    plan = build_plan(request(), "ltx")
    assert plan.model == "ltx-2.5" and plan.rendered_frames == 121
    assert plan.steps == 8 and plan.total_steps == 11


def test_turbo_defaults_to_six_steps_and_explicit_steps_win():
    assert build_plan(request(turbo=True), "h3").steps == 6
    assert build_plan(request(turbo=True, steps=8), "h3").steps == 8


def test_size_is_snapped_to_the_model_multiple_and_clamped():
    h3 = build_plan(request(width=1010, height=250), "h3")
    assert (h3.width, h3.height) == (1008, 256)
    ltx = build_plan(request(width=1000, height=700), "ltx")
    assert (ltx.width, ltx.height) == (1024, 704)
    assert build_plan(request(width=5000, height=5000), "ltx").width == 1920


def test_seed_is_kept_when_given_and_random_otherwise():
    assert build_plan(request(seed=0), "h3").seed == 0
    assert build_plan(request(seed=1234), "h3").seed == 1234
    assert len({build_plan(request(), "h3").seed for _ in range(5)}) > 1


def test_guidance_only_applies_to_h3():
    assert build_plan(request(guidance=3.5), "h3").guidance == 3.5
    assert build_plan(request(guidance=3.5), "ltx").guidance == 1.0


def test_lora_weight_zero_means_one():
    plan = build_plan(request(loras=[video_pb2.LoraWeight(path="/l/a.safetensors", weight=0)]), "h3")
    assert plan.loras[0].weight == 1.0


@pytest.mark.parametrize(("kwargs", "mode"), [
    ({}, Mode.VIDEO_MODE_TEXT),
    ({"first_frame_path": "/a.png"}, Mode.VIDEO_MODE_FRAMES),
    ({"last_frame_path": "/a.png"}, Mode.VIDEO_MODE_FRAMES),
    ({"continue_from_path": "/a.mp4"}, Mode.VIDEO_MODE_CONTINUATION),
    ({"references": [video_pb2.Reference(path="/r.png")]}, Mode.VIDEO_MODE_REFERENCES),
])
def test_mode_is_inferred_when_unspecified(kwargs, mode):
    assert infer_mode(request(**kwargs)) == mode


def test_references_select_the_ref2va_dit():
    refs = [video_pb2.Reference(path="/r.png", role="character")]
    plan = build_plan(request(mode=Mode.VIDEO_MODE_REFERENCES, references=refs), "h3")
    assert plan.uses_ref2va and plan.references[0].role == "character"


@pytest.mark.parametrize(("family", "kwargs", "message"), [
    ("h3", {"prompt": "  "}, "prompt"),
    ("h3", {"output_path": ""}, "output_path"),
    ("h3", {"fps": 30}, "fps"),
    ("h3", {"model": "ltx-2.5"}, "not served"),
    ("ltx", {"model": "minimax-h3"}, "not served"),
    ("h3", {"steps": 2}, "steps"),
    ("h3", {"steps": 500}, "steps"),
    ("h3", {"guidance": 0.5}, "guidance"),
    ("h3", {"seed": 2**40}, "seed"),
    ("ltx", {"turbo": True}, "Turbo"),
    ("ltx", {"audio_path": "/m.wav"}, "audio"),
    ("ltx", {"references": [video_pb2.Reference(path="/r.png")]}, "references"),
    ("h3", {"mode": Mode.VIDEO_MODE_TEXT, "first_frame_path": "/a.png"}, "TEXT"),
    ("h3", {"mode": Mode.VIDEO_MODE_FRAMES}, "FRAMES"),
    ("h3", {"mode": Mode.VIDEO_MODE_REFERENCES}, "REFERENCES"),
    ("h3", {"mode": Mode.VIDEO_MODE_REFERENCES, "references": [video_pb2.Reference(path="/r.png", role="villain")]}, "role"),
    ("h3", {"mode": Mode.VIDEO_MODE_REFERENCES, "references": [video_pb2.Reference(path=f"/r{i}.png") for i in range(5)]}, "at most"),
    ("h3", {"mode": Mode.VIDEO_MODE_CONTINUATION}, "continue_from_path"),
    ("h3", {"mode": Mode.VIDEO_MODE_CONTINUATION, "continue_from_path": "/p.mp4", "first_frame_path": "/a.png"}, "first_frame"),
    ("ltx", {"mode": Mode.VIDEO_MODE_CONTINUATION, "continue_from_path": "/p.mp4", "last_frame_path": "/a.png"}, "last_frame"),
    ("h3", {"loras": [video_pb2.LoraWeight(path="/l.safetensors", weight=3)]}, "weight"),
    ("h3", {"loras": [video_pb2.LoraWeight(path=f"/l{i}.safetensors", weight=1) for i in range(5)]}, "at most"),
])
def test_invalid_requests_are_refused_with_a_clear_message(family, kwargs, message):
    with pytest.raises(ValueError, match=message):
        build_plan(request(**kwargs), family, previous_frames=100)


# --- continuation ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("previous", "overlap"), [(5, 5), (8, 5), (9, 9), (13, 13), (17, 17), (100, 17)])
def test_h3_overlap_follows_the_anchors(previous, overlap):
    assert h3_overlap(previous) == overlap


def test_h3_overlap_needs_a_few_frames():
    with pytest.raises(ValueError, match="at least 5"):
        h3_overlap(4)


def test_h3_continuation_drops_the_overlap_and_never_returns_fewer_frames_than_asked():
    plan = build_plan(request(mode=Mode.VIDEO_MODE_CONTINUATION, continue_from_path="/p.mp4", frames=48), "h3", 100)
    assert plan.overlap == 17 and plan.rendered_frames == 73
    assert plan.output_frames == 56 >= 48


def test_ltx_continuation_reuses_a_second_of_the_previous_sequence():
    plan = build_plan(request(mode=Mode.VIDEO_MODE_CONTINUATION, continue_from_path="/p.mp4", frames=48), "ltx", 100)
    assert plan.overlap == 25 and plan.rendered_frames == 73 and plan.output_frames == 48
    short = build_plan(request(mode=Mode.VIDEO_MODE_CONTINUATION, continue_from_path="/p.mp4", frames=1), "ltx", 10)
    assert short.overlap == 10 and short.output_frames >= 1


def test_continuation_caps_at_the_grid_maximum():
    plan = build_plan(request(mode=Mode.VIDEO_MODE_CONTINUATION, continue_from_path="/p.mp4", frames=5000), "h3", 100)
    assert plan.rendered_frames == 362 and plan.output_frames == 345


def test_continuation_without_a_frame_count_is_refused():
    with pytest.raises(ValueError, match="frames of the previous"):
        build_plan(request(mode=Mode.VIDEO_MODE_CONTINUATION, continue_from_path="/p.mp4"), "h3", None)


# --- files -------------------------------------------------------------------------------------------------------------


def test_check_files_reports_missing_inputs_and_output_folder(tmp_path):
    missing = build_plan(request(first_frame_path=str(tmp_path / "nope.png"), output_path=str(tmp_path / "o.mp4")), "ltx")
    with pytest.raises(ValueError, match="file not found"):
        check_files(missing)
    first = tmp_path / "a.png"
    first.write_bytes(b"x")
    ok = build_plan(request(first_frame_path=str(first), output_path=str(tmp_path / "o.mp4")), "ltx")
    check_files(ok)
    bad_out = build_plan(request(first_frame_path=str(first), output_path=str(tmp_path / "no" / "o.mp4")), "ltx")
    with pytest.raises(ValueError, match="output folder"):
        check_files(bad_out)
