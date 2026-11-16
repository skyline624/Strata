"""Mapping of an `ImageRequest` to a validated `GenerationPlan` (pure, no GPU, no image decoding).

Port of the rules of studio-sequences `domaine/images.py`, with these differences: sizes are rounded to the model's step
instead of refused, a request is one prompt for `count` images (image i uses seed + i), and the roles of the proto map to
the two ways the old code fed images to Qwen-Image:
- "edit": the image-to-image source (`image_depart`): centre-cropped to the size asked, encoded by the VAE, noised to
  `strength` (`transformation`) and denoised from there. At most one.
- "subject", "style", "": references (`edit_image` of DiffSynth): they add tokens to the DiT and guide the content without
  fixing the composition. DiffSynth has no separate style path: the role is kept for the metrics only. At most two,
  because each reference costs as many DiT tokens as the image produced (beyond two at 1 Mpx a 24 GiB card is full).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path

from serveur_ia_engine.proto.image.v1 import image_pb2

MODEL = "qwen-image-2.1"
ROLES = ("", "edit", "subject", "style")
MAX_REFERENCES = 2
MAX_LORAS = 2
MAX_COUNT = 8
SIZE_MULTIPLE, MIN_SIZE, MAX_SIZE, DEFAULT_SIZE = 32, 256, 2048, 1024
MIN_STEPS, MAX_STEPS, DEFAULT_STEPS = 4, 100, 40
# Image-to-image: share of the denoising redone from the start image. 0.8 keeps the scene and the framing, 1 ignores the
# start image (measured on studio-sequences, 21/10).
DEFAULT_STRENGTH = 0.8
# Qwen-Image-2.1 is distilled to need no guidance: one DiT pass per step.
DEFAULT_GUIDANCE, MAX_GUIDANCE = 1.0, 20.0
MAX_PROMPT = 4000
SEED_MAX = 2**32 - 1  # DiffSynth seeds a numpy generator


@dataclass(frozen=True, slots=True)
class ReferenceInput:
    path: Path
    role: str


@dataclass(frozen=True, slots=True)
class LoraInput:
    path: Path
    weight: float


@dataclass(frozen=True, slots=True)
class GenerationPlan:
    model: str
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    guidance: float
    strength: float
    seed: int
    count: int
    start: Path | None  # the "edit" source
    references: tuple[ReferenceInput, ...]  # every other reference
    loras: tuple[LoraInput, ...]
    output_dir: Path

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(self.seed + i for i in range(self.count))

    @property
    def total_steps(self) -> int:
        """Denoising steps the progress bar counts, for the whole batch."""
        return self.steps * self.count

    @property
    def pixels(self) -> int:
        return self.width * self.height


def _snap_size(value: int, default: int = DEFAULT_SIZE) -> int:
    """Nearest valid side (multiple of 32, 256 to 2048); 0 means the default."""
    return default if value == 0 else min(MAX_SIZE, max(MIN_SIZE, round(value / SIZE_MULTIPLE) * SIZE_MULTIPLE))


def image_name(index: int, seed: int) -> str:
    return f"image-{index + 1:02d}-seed{seed}.png"


def build_plan(request: image_pb2.ImageRequest) -> GenerationPlan:
    """Validate `request` and fix everything the engine decides itself.

    Raises ValueError with a message meant for the client (the gRPC layer turns it into INVALID_ARGUMENT)."""
    model = request.model or MODEL
    if not model.startswith(MODEL):
        raise ValueError(f"model {model!r} is not served by this engine (expected {MODEL}*)")
    if not request.prompt.strip():
        raise ValueError("prompt is empty")
    if len(request.prompt) > MAX_PROMPT:
        raise ValueError(f"prompt is longer than {MAX_PROMPT} characters")
    if not request.output_dir:
        raise ValueError("output_dir is empty")

    if any(r.role not in ROLES for r in request.references):
        raise ValueError(f"reference role must be one of {[r for r in ROLES if r]} or empty")
    if any(not r.path for r in request.references):
        raise ValueError("reference path is empty")
    edits = [Path(r.path) for r in request.references if r.role == "edit"]
    refs = tuple(ReferenceInput(Path(r.path), r.role) for r in request.references if r.role != "edit")
    if len(edits) > 1:
        raise ValueError("at most one 'edit' reference (the image-to-image source)")
    if len(refs) > MAX_REFERENCES:
        raise ValueError(f"at most {MAX_REFERENCES} subject / style references")

    strength = request.strength or DEFAULT_STRENGTH
    if not 0 < strength <= 1:  # also false for NaN
        raise ValueError("strength must be in ]0, 1]")
    steps = request.steps or DEFAULT_STEPS
    if not MIN_STEPS <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be between {MIN_STEPS} and {MAX_STEPS}")
    guidance = request.guidance if request.HasField("guidance") else DEFAULT_GUIDANCE
    if not DEFAULT_GUIDANCE <= guidance <= MAX_GUIDANCE:  # false for NaN too
        raise ValueError(f"guidance must be between 1 (no classifier-free guidance) and {MAX_GUIDANCE:g}")

    count = request.count or 1
    if count > MAX_COUNT:
        raise ValueError(f"at most {MAX_COUNT} images per call")
    if request.HasField("seed"):
        seed = request.seed
        if seed + count - 1 > SEED_MAX:
            raise ValueError(f"seed + count - 1 must fit in 32 bits (at most {SEED_MAX})")
    else:
        seed = secrets.randbelow(SEED_MAX - count + 2)  # every seed + i stays in range

    if len(request.loras) > MAX_LORAS:
        raise ValueError(f"at most {MAX_LORAS} LoRA")
    loras = tuple(LoraInput(Path(item.path), item.weight or 1.0) for item in request.loras)
    if any(not lora.path.name or not 0 < lora.weight <= 2 for lora in loras):
        raise ValueError("a LoRA needs a path and a weight in ]0, 2]")

    return GenerationPlan(
        model=model, prompt=request.prompt, negative_prompt=request.negative_prompt,
        width=_snap_size(request.width), height=_snap_size(request.height), steps=steps, guidance=guidance,
        strength=strength, seed=seed, count=count, start=edits[0] if edits else None, references=refs, loras=loras,
        output_dir=Path(request.output_dir),
    )


def check_files(plan: GenerationPlan) -> None:
    """Every input file exists and the output folder does; ValueError otherwise."""
    inputs = [plan.start, *(r.path for r in plan.references), *(lora.path for lora in plan.loras)]
    for path in inputs:
        if path is not None and not path.is_file():
            raise ValueError(f"file not found: {path}")
    if not plan.output_dir.is_dir():
        raise ValueError(f"output folder does not exist: {plan.output_dir}")
