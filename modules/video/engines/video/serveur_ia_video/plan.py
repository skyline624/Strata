"""Frame grids and the mapping of a `VideoRequest` to a validated `GenerationPlan` (pure, no GPU, no file reads).

Grids (24 fps for both engines):
- H3: 17n + 5 frames, at most 362 (21 blocks).
- LTX-2.5: 8n + 1 frames, at most 481 (60 blocks).
Continuation: the last frames of the previous sequence open the render (the model regenerates and extends them); the
file written drops that overlap, so `output_frames = rendered_frames - overlap`.
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from pathlib import Path

from serveur_ia_engine.proto.video.v1 import video_pb2

FPS = 24
ROLES = ("", "structure", "character", "style")
MAX_REFERENCES = 4
MAX_LORAS = 4
MIN_SIZE, MAX_SIZE = 256, 1920
DEFAULT_WIDTH, DEFAULT_HEIGHT = 768, 512
DEFAULT_FRAMES = 121  # 5 s
H3_STEPS, H3_TURBO_STEPS = 30, 6  # turbo: validated at 6 steps (4 leaves trails on motion)
H3_MIN_STEPS, H3_MAX_STEPS = 4, 100
LTX_STEPS, LTX_REFINE_STEPS = 8, 3  # the distilled DiT: 8 steps at half resolution, x2 upsampling, 3 refine steps


@dataclass(frozen=True, slots=True)
class FrameGrid:
    quantum: int
    base: int
    max_frames: int

    @property
    def label(self) -> str:
        return f"{self.quantum}n+{self.base}"

    @property
    def max_blocks(self) -> int:
        return (self.max_frames - self.base) // self.quantum

    def nearest(self, frames: int) -> int:
        """Closest frame count on the grid (ties go up), at least one block, at most `max_frames`."""
        blocks = math.floor((frames - self.base) / self.quantum + 0.5)
        return self.base + min(self.max_blocks, max(1, blocks)) * self.quantum

    def at_least(self, frames: int) -> int:
        """Smallest frame count on the grid that holds `frames` (capped at `max_frames`)."""
        blocks = math.ceil((frames - self.base) / self.quantum)
        return self.base + min(self.max_blocks, max(1, blocks)) * self.quantum


H3_GRID = FrameGrid(17, 5, 362)
LTX_GRID = FrameGrid(8, 1, 481)
GRIDS = {"h3": H3_GRID, "ltx": LTX_GRID}
# DiffSynth rounds H3 sizes up to a multiple of 32 itself (432 became 448): snap here so the reported size is the real one.
SIZE_MULTIPLE = {"h3": 32, "ltx": 64}
MODEL_PREFIX = {"h3": "minimax-h3", "ltx": "ltx-2.5"}
DEFAULT_MODEL = {"h3": "minimax-h3", "ltx": "ltx-2.5"}
# Frames of the previous sequence reused by a continuation.
LTX_OVERLAP = 25
H3_MAX_OVERLAP, H3_ANCHOR_STEP, H3_MAX_ANCHORS = 17, 4, 5

Mode = video_pb2.VideoMode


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
    family: str  # "h3" | "ltx"
    model: str
    mode: int  # video_pb2.VideoMode
    prompt: str
    negative_prompt: str
    width: int
    height: int
    requested_frames: int
    rendered_frames: int  # on the grid, overlap included
    overlap: int  # frames reused from the previous sequence (continuation), 0 otherwise
    steps: int
    guidance: float
    seed: int
    turbo: bool
    first_frame: Path | None
    last_frame: Path | None
    references: tuple[ReferenceInput, ...]
    audio_path: Path | None
    continue_from: Path | None
    loras: tuple[LoraInput, ...]
    output_path: Path
    fps: int = FPS

    @property
    def output_frames(self) -> int:
        return self.rendered_frames - self.overlap

    @property
    def uses_ref2va(self) -> bool:
        return bool(self.references)

    @property
    def total_steps(self) -> int:
        """Denoising steps the progress bar counts."""
        return self.steps if self.family == "h3" else LTX_STEPS + LTX_REFINE_STEPS


def h3_overlap(previous_frames: int) -> int:
    """Frames of the previous sequence H3 reuses: up to 5 anchors, 4 frames apart (17 frames)."""
    anchors = min(H3_MAX_ANCHORS, 1 + (previous_frames - 1) // H3_ANCHOR_STEP)
    if anchors < 2:
        raise ValueError(f"the previous sequence has {previous_frames} frames: continuation needs at least 5")
    return (anchors - 1) * H3_ANCHOR_STEP + 1


def _snap_size(value: int, multiple: int, default: int) -> int:
    """Nearest valid side (multiple of the model's step, 256 to 1920); 0 means the default."""
    return default if value == 0 else min(MAX_SIZE, max(MIN_SIZE, round(value / multiple) * multiple))


def infer_mode(request: video_pb2.VideoRequest) -> int:
    if request.mode != Mode.VIDEO_MODE_UNSPECIFIED:
        return request.mode
    if request.continue_from_path:
        return Mode.VIDEO_MODE_CONTINUATION
    if request.references:
        return Mode.VIDEO_MODE_REFERENCES
    if request.first_frame_path or request.last_frame_path:
        return Mode.VIDEO_MODE_FRAMES
    return Mode.VIDEO_MODE_TEXT


def build_plan(request: video_pb2.VideoRequest, family: str, previous_frames: int | None = None) -> GenerationPlan:
    """Validate `request` for `family` ("h3" | "ltx") and fix everything the engine decides itself.

    `previous_frames`: frame count of `continue_from_path`, probed by the caller (needed for a continuation).
    Raises ValueError with a message meant for the client (the gRPC layer turns it into INVALID_ARGUMENT)."""
    if family not in GRIDS:
        raise ValueError(f"unknown engine family {family!r}")
    h3 = family == "h3"
    model = request.model or DEFAULT_MODEL[family]
    if not model.startswith(MODEL_PREFIX[family]):
        raise ValueError(f"model {model!r} is not served by this engine (expected {MODEL_PREFIX[family]}*)")
    if not request.prompt.strip():
        raise ValueError("prompt is empty")
    if request.fps not in (0, FPS):
        raise ValueError(f"fps is fixed at {FPS}, got {request.fps}")
    if not request.output_path:
        raise ValueError("output_path is empty")

    mode = infer_mode(request)
    if mode not in (Mode.VIDEO_MODE_TEXT, Mode.VIDEO_MODE_FRAMES, Mode.VIDEO_MODE_REFERENCES, Mode.VIDEO_MODE_CONTINUATION):
        raise ValueError(f"unknown mode {request.mode}")
    refs = tuple(ReferenceInput(Path(r.path), r.role) for r in request.references)
    first = Path(request.first_frame_path) if request.first_frame_path else None
    last = Path(request.last_frame_path) if request.last_frame_path else None
    cont = Path(request.continue_from_path) if request.continue_from_path else None
    audio = Path(request.audio_path) if request.audio_path else None

    if refs and not h3:
        raise ValueError("LTX-2.5 takes no references (H3 ref2va only)")
    if audio and not h3:
        raise ValueError("LTX-2.5 takes no imposed audio track (H3 only)")
    if len(refs) > MAX_REFERENCES:
        raise ValueError(f"at most {MAX_REFERENCES} references")
    if any(r.role not in ROLES for r in refs):
        raise ValueError(f"reference role must be one of {[r for r in ROLES if r]} or empty")
    if any(not r.path.name for r in refs):
        raise ValueError("reference path is empty")
    if mode == Mode.VIDEO_MODE_TEXT and (first or last or refs or cont):
        raise ValueError("TEXT mode takes no frames, references or previous sequence")
    if mode == Mode.VIDEO_MODE_FRAMES:
        if not (first or last):
            raise ValueError("FRAMES mode needs first_frame_path and/or last_frame_path")
        if refs or cont:
            raise ValueError("FRAMES mode takes no references or previous sequence")
    if mode == Mode.VIDEO_MODE_REFERENCES:
        if not refs:
            raise ValueError("REFERENCES mode needs at least one reference")
        if first or last or cont:
            raise ValueError("REFERENCES mode takes no first/last frame or previous sequence")
    if mode == Mode.VIDEO_MODE_CONTINUATION:
        if not cont:
            raise ValueError("CONTINUATION mode needs continue_from_path")
        if first:
            raise ValueError("a continuation already starts from the previous sequence: no first_frame_path")
        if last and not h3:
            raise ValueError("an LTX-2.5 continuation takes no last_frame_path")
    grid = GRIDS[family]
    wanted = request.frames or DEFAULT_FRAMES
    overlap = 0
    if mode == Mode.VIDEO_MODE_CONTINUATION:
        if previous_frames is None or previous_frames < 1:
            raise ValueError("cannot count the frames of the previous sequence")
        overlap = h3_overlap(previous_frames) if h3 else min(LTX_OVERLAP, previous_frames)
        rendered = grid.at_least(wanted + overlap)
        if rendered - overlap < 1:
            raise ValueError("the previous sequence leaves no room for new frames")
    else:
        rendered = grid.nearest(wanted)

    multiple = SIZE_MULTIPLE[family]
    width = _snap_size(request.width, multiple, DEFAULT_WIDTH)
    height = _snap_size(request.height, multiple, DEFAULT_HEIGHT)

    if h3:
        steps = request.steps or (H3_TURBO_STEPS if request.turbo else H3_STEPS)
        if not H3_MIN_STEPS <= steps <= H3_MAX_STEPS:
            raise ValueError(f"steps must be between {H3_MIN_STEPS} and {H3_MAX_STEPS}")
    else:
        steps = LTX_STEPS  # distilled: the request's step count does not apply
    if request.turbo and not h3:
        raise ValueError("the Turbo LoRA is an H3 option")
    guidance = request.guidance if request.HasField("guidance") else 1.0
    if guidance < 1.0:
        raise ValueError("guidance must be >= 1 (1 = no classifier-free guidance)")
    if not h3:
        guidance = 1.0  # distilled DiT, CFG 1

    if len(request.loras) > MAX_LORAS:
        raise ValueError(f"at most {MAX_LORAS} LoRA")
    loras = tuple(LoraInput(Path(item.path), item.weight or 1.0) for item in request.loras)
    if any(not lora.path.name or not 0 < lora.weight <= 2 for lora in loras):
        raise ValueError("a LoRA needs a path and a weight in ]0, 2]")

    if request.HasField("seed") and request.seed > 0xFFFFFFFF:
        raise ValueError("seed must fit in 32 bits (DiffSynth seeds a numpy generator)")
    seed = request.seed if request.HasField("seed") else secrets.randbits(32)
    return GenerationPlan(
        family=family, model=model, mode=mode, prompt=request.prompt, negative_prompt=request.negative_prompt,
        width=width, height=height, requested_frames=request.frames, rendered_frames=rendered, overlap=overlap,
        steps=steps, guidance=guidance, seed=seed, turbo=request.turbo, first_frame=first, last_frame=last,
        references=refs, audio_path=audio, continue_from=cont, loras=loras, output_path=Path(request.output_path),
    )


def check_files(plan: GenerationPlan) -> None:
    """Every input file exists and the output folder does; ValueError otherwise."""
    inputs = [plan.first_frame, plan.last_frame, plan.audio_path, plan.continue_from,
              *(r.path for r in plan.references), *(lora.path for lora in plan.loras)]
    for path in inputs:
        if path is not None and not path.is_file():
            raise ValueError(f"file not found: {path}")
    if not plan.output_path.parent.is_dir():
        raise ValueError(f"output folder does not exist: {plan.output_path.parent}")
