"""Mapping of a `GenerateRequest` to a validated `Plan` (pure, no GPU, no torch).

The public names of the side views are the French ones of the 3D module (the brain keeps one naming for both engines);
Pixal3D's own names are in `PIXAL3D_VIEWS`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

PIPELINES = ("1024_cascade",)  # 1536: the final decode does not fit on a 3090
# Public view name -> Pixal3D name of the fixed orbit (front 0 deg = the main image, left 90, back 180, right 270).
PIXAL3D_VIEWS = {"gauche": "left", "arriere": "back", "droite": "right"}
# Order of the views in the bundle: the main image stays first (it is the reference camera), then the orbit order.
VIEW_ORDER = ("gauche", "arriere", "droite")
TEXTURE_SIZES = (1024, 2048, 4096)
MIN_STEPS, MAX_STEPS = 1, 100
MAX_GUIDANCE = 30.0
MIN_FACES, MAX_FACES = 1_000, 2_000_000
MIN_FOV, MAX_FOV = 1.0, 170.0

# Pixal3D's own defaults (pixal3d_engine.SAMPLER_DEFAULTS): 12 steps everywhere, guidance 7.5 / 7.5 / 1.0.
DEFAULT_STEPS = 12
DEFAULT_GUIDANCE = {"structure": 7.5, "shape": 7.5, "texture": 1.0}


@dataclass(frozen=True, slots=True)
class Plan:
    image_path: Path
    views: tuple[tuple[str, Path], ...]  # (public name, path), in VIEW_ORDER
    pipeline_type: str
    seed: int
    structure: dict  # {"steps", "guidance_strength"} as the sampler of pixal3d_engine takes them
    shape: dict
    texture: dict
    texture_size: int
    faces: int
    fov_radians: float | None  # None = estimated (single image) or the 20 degrees of the orbit (side views)
    remove_background: bool
    output_path: Path

    @property
    def kind(self) -> str:
        return "mv" if self.views else "single"


def _stage(request, name: str) -> dict:
    if not request.HasField(name):
        return {"steps": DEFAULT_STEPS, "guidance_strength": DEFAULT_GUIDANCE[name]}
    settings = getattr(request, name)
    if not MIN_STEPS <= settings.steps <= MAX_STEPS:
        raise ValueError(f"{name}: steps must be between {MIN_STEPS} and {MAX_STEPS}")
    if not (math.isfinite(settings.guidance) and 0 <= settings.guidance <= MAX_GUIDANCE):
        raise ValueError(f"{name}: guidance must be between 0 and {MAX_GUIDANCE:g}")
    return {"steps": int(settings.steps), "guidance_strength": float(settings.guidance)}


def build_plan(request) -> Plan:
    """Raises ValueError (the gRPC layer turns it into INVALID_ARGUMENT)."""
    if not request.image_path:
        raise ValueError("image_path is required")
    if not request.output_path:
        raise ValueError("output_path is required")
    if request.pipeline_type not in PIPELINES:
        raise ValueError(f"pipeline_type must be one of {', '.join(PIPELINES)}")
    unknown = sorted(set(request.views) - set(PIXAL3D_VIEWS))
    if unknown:
        raise ValueError(f"unknown view {unknown[0]!r} (expected {', '.join(PIXAL3D_VIEWS)})")
    if request.texture_size not in TEXTURE_SIZES:
        raise ValueError(f"texture_size must be one of {', '.join(map(str, TEXTURE_SIZES))}")
    if not MIN_FACES <= request.faces <= MAX_FACES:
        raise ValueError(f"faces must be between {MIN_FACES} and {MAX_FACES}")
    fov = None
    if request.HasField("fov_degrees"):
        if not (math.isfinite(request.fov_degrees) and MIN_FOV <= request.fov_degrees <= MAX_FOV):
            raise ValueError(f"fov_degrees must be between {MIN_FOV:g} and {MAX_FOV:g}")
        fov = math.radians(request.fov_degrees)
    return Plan(
        image_path=Path(request.image_path),
        views=tuple((name, Path(request.views[name])) for name in VIEW_ORDER if name in request.views),
        pipeline_type=request.pipeline_type,
        seed=int(request.seed),
        structure=_stage(request, "structure"),
        shape=_stage(request, "shape"),
        texture=_stage(request, "texture"),
        texture_size=int(request.texture_size),
        faces=int(request.faces),
        fov_radians=fov,
        remove_background=bool(request.remove_background),
        output_path=Path(request.output_path),
    )


def check_files(plan: Plan) -> None:
    """Raises ValueError when an input image is missing or the output folder does not exist."""
    for path in (plan.image_path, *(p for _, p in plan.views)):
        if not path.is_file():
            raise ValueError(f"image not found: {path}")
    if not plan.output_path.parent.is_dir():
        raise ValueError(f"output folder not found: {plan.output_path.parent}")
