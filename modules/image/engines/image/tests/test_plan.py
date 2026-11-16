"""Request -> plan: rounding, defaults, roles, seeds, limits (pure, no GPU)."""

import pytest
from serveur_ia_engine.proto.image.v1 import image_pb2

from serveur_ia_image.plan import SEED_MAX, build_plan, check_files, image_name


def request(tmp_path, **kw):
    return image_pb2.ImageRequest(prompt="a lighthouse", output_dir=str(tmp_path), **kw)


def test_defaults(tmp_path):
    plan = build_plan(request(tmp_path))
    assert (plan.model, plan.width, plan.height, plan.steps, plan.guidance, plan.count) == ("qwen-image-2.1", 1024, 1024, 40, 1.0, 1)
    assert plan.strength == 0.8 and plan.start is None and plan.references == () and plan.loras == ()
    assert 0 <= plan.seed <= SEED_MAX and plan.seeds == (plan.seed,)


@pytest.mark.parametrize(("asked", "got"), [(0, 1024), (1000, 992), (1008, 1024), (1024, 1024), (100, 256), (5000, 2048), (1366, 1376)])
def test_sizes_are_rounded_to_32_and_clamped(tmp_path, asked, got):
    plan = build_plan(request(tmp_path, width=asked, height=asked))
    assert plan.width == plan.height == got
    assert plan.width % 32 == 0


def test_count_images_use_seed_plus_i(tmp_path):
    plan = build_plan(request(tmp_path, seed=100, count=3))
    assert plan.seeds == (100, 101, 102) and plan.total_steps == 120
    assert [image_name(i, s) for i, s in enumerate(plan.seeds)] == [
        "image-01-seed100.png", "image-02-seed101.png", "image-03-seed102.png"]


def test_seed_zero_is_a_seed_and_the_last_seed_must_fit(tmp_path):
    assert build_plan(request(tmp_path, seed=0)).seeds == (0,)
    assert build_plan(request(tmp_path, seed=SEED_MAX - 2, count=3)).seeds[-1] == SEED_MAX
    with pytest.raises(ValueError, match="32 bits"):
        build_plan(request(tmp_path, seed=SEED_MAX - 1, count=3))


def test_random_seed_leaves_room_for_the_batch(tmp_path):
    for _ in range(50):
        assert build_plan(request(tmp_path, count=8)).seeds[-1] <= SEED_MAX


def test_roles_map_to_the_start_image_and_to_references(tmp_path):
    a, b, c = (str(tmp_path / n) for n in ("a.png", "b.png", "c.png"))
    plan = build_plan(request(tmp_path, strength=0.6, references=[
        image_pb2.Reference(path=a, role="edit"), image_pb2.Reference(path=b, role="subject"),
        image_pb2.Reference(path=c, role="style")]))
    assert str(plan.start) == a and plan.strength == pytest.approx(0.6)
    assert [(str(r.path), r.role) for r in plan.references] == [(b, "subject"), (c, "style")]
    # the engine default (empty role) is a reference too
    plan = build_plan(request(tmp_path, references=[image_pb2.Reference(path=a)]))
    assert plan.start is None and plan.references[0].role == ""


def test_reference_limits(tmp_path):
    ref = lambda role: image_pb2.Reference(path=str(tmp_path / "r.png"), role=role)  # noqa: E731
    with pytest.raises(ValueError, match="at most one 'edit'"):
        build_plan(request(tmp_path, references=[ref("edit"), ref("edit")]))
    with pytest.raises(ValueError, match="at most 2"):
        build_plan(request(tmp_path, references=[ref("subject"), ref("style"), ref("")]))
    with pytest.raises(ValueError, match="role"):
        build_plan(request(tmp_path, references=[ref("pose")]))
    with pytest.raises(ValueError, match="path is empty"):
        build_plan(request(tmp_path, references=[image_pb2.Reference(path="", role="subject")]))
    # an edit source does not count against the two references
    assert build_plan(request(tmp_path, references=[ref("edit"), ref("subject"), ref("style")])).start is not None


def test_strength_guidance_steps_limits(tmp_path):
    assert build_plan(request(tmp_path, strength=1.0)).strength == 1.0
    for bad in ({"strength": 1.5}, {"strength": -0.1}, {"steps": 3}, {"steps": 101}, {"guidance": 0.5}, {"guidance": 30.0},
                {"guidance": float("nan")}, {"count": 9}):
        with pytest.raises(ValueError):
            build_plan(request(tmp_path, **bad))
    with pytest.raises(ValueError, match="prompt is empty"):
        build_plan(image_pb2.ImageRequest(prompt="  ", output_dir=str(tmp_path)))
    assert build_plan(request(tmp_path, guidance=4.0)).guidance == 4.0
    assert build_plan(request(tmp_path, steps=4)).steps == 4


def test_model_prompt_and_output_dir(tmp_path):
    assert build_plan(request(tmp_path, model="qwen-image-2.1-noctq")).model == "qwen-image-2.1-noctq"
    with pytest.raises(ValueError, match="not served"):
        build_plan(request(tmp_path, model="flux"))
    with pytest.raises(ValueError, match="longer"):
        build_plan(image_pb2.ImageRequest(prompt="x" * 4001, output_dir=str(tmp_path)))
    with pytest.raises(ValueError, match="output_dir"):
        build_plan(image_pb2.ImageRequest(prompt="x"))


def test_loras(tmp_path):
    lora = lambda w: image_pb2.LoraWeight(path=str(tmp_path / "l.safetensors"), weight=w)  # noqa: E731
    plan = build_plan(request(tmp_path, loras=[lora(0.0), lora(1.5)]))
    assert [item.weight for item in plan.loras] == [1.0, 1.5]  # 0 = default weight
    with pytest.raises(ValueError, match="at most 2"):
        build_plan(request(tmp_path, loras=[lora(1), lora(1), lora(1)]))
    with pytest.raises(ValueError, match="weight"):
        build_plan(request(tmp_path, loras=[lora(2.5)]))


def test_check_files(tmp_path):
    ref = tmp_path / "r.png"
    plan = build_plan(request(tmp_path, references=[image_pb2.Reference(path=str(ref), role="subject")]))
    with pytest.raises(ValueError, match="file not found"):
        check_files(plan)
    ref.write_bytes(b"x")
    check_files(plan)
    gone = build_plan(image_pb2.ImageRequest(prompt="x", output_dir=str(tmp_path / "nope")))
    with pytest.raises(ValueError, match="output folder"):
        check_files(gone)
