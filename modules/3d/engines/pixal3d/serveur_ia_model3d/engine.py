"""Pixal3D, resident on two cards: both pipelines (single image and side views) are loaded once at start-up.

The four flow models of a pipeline (about 20 GiB in bf16) do not fit twice in the cards next to the decoders, DINOv3, BiRefNet and MoGe
that the two pipelines share. So only the pipeline in use has its flow models on the GPUs; the other one is parked in host RAM and
swapped in (about 20 GiB over PCIe) when a request needs it. The swap lives here, around `pixal3d_engine.Pixal3DEngine`
(the wrapper pinned with the Pixal3D code in the runtime): the upstream code is not touched.

Progress comes from `Pixal3DEngine.on(pipe, stage)`, entered once per step of `generate` and of `run_placed`: the n-th entry of a
generation is the n-th stage of `STAGES`."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plan import PIXAL3D_VIEWS, Plan

log = logging.getLogger("serveur_ia_model3d")

# The stages of one generation, in the order `on()` is entered. The single-image pipeline starts with the preparation
# (background removal, camera); with side views the bundle is built before (load_views) and generate starts at the structure.
STAGES_SINGLE = ("prepare", "structure", "shape", "upscale", "shape_hr", "texture", "decode", "export")
STAGES_MV = STAGES_SINGLE[1:]

# Card of each group of models. The decoders go with shape 1024 and texture: the upscale and the final decode need ~15 GB
# of working memory, and the card of structure, shape 512, BiRefNet and MoGe (11.7 GB resident) ran out at 1536 (2026-11-20).
PLACEMENT = {"ss": 0, "s512": 0, "aux": 0, "s1024": 1, "tex": 1, "dec": 1}

# Flow models of a pipeline (pipe.models key) -> the placement stage of pixal3d_engine that holds them.
FLOW_STAGES = {
    "sparse_structure_flow_model": "ss",
    "shape_slat_flow_model_512": "s512",
    "shape_slat_flow_model_1024": "s1024",
    "tex_slat_flow_model_1024": "tex",
}
# Every model of a pipeline -> its placement stage, as pixal3d_engine.load places them (the decoders are shared by both).
MODEL_STAGES = {
    **FLOW_STAGES,
    "sparse_structure_decoder": "ss",
    "shape_slat_decoder": "dec",
    "tex_slat_decoder": "dec",
}


class Cancelled(Exception):
    """The client went away: the generation stops at the next stage."""


@dataclass(frozen=True, slots=True)
class Config:
    weights: str
    dino: str
    birefnet: str
    moge: str | None
    hub: str
    work: str

    @classmethod
    def from_env(cls, env) -> Config:
        base = env.get("PIXAL3D_IMPORT_DIR", "/import/studio-modules/trois_d")
        return cls(
            weights=env.get("PIXAL3D_WEIGHTS", f"{base}/pixal3d"),
            dino=env.get("PIXAL3D_DINO", f"{base}/dinov3-vitl16"),
            birefnet=env.get("PIXAL3D_BIREFNET", f"{base}/birefnet"),
            moge=env.get("PIXAL3D_MOGE", f"{base}/moge-2-vitl/model.pt") or None,
            hub=env.get("TORCH_HOME", "/opt/pixal3d/hubcache"),
            work=env.get("PIXAL3D_WORK_DIR", "/tmp/pixal3d"),
        )


class Job:
    """What the service hands to `generate`: where to report and how to know the client left."""

    def __init__(self, progress: Callable[[float, float, str], None], cancelled: Callable[[], bool]) -> None:
        self.progress = progress
        self.cancelled = cancelled


def is_out_of_memory(error: BaseException) -> bool:
    """torch.cuda.OutOfMemoryError (torch.OutOfMemoryError in recent versions), without importing torch, or a CUDA out of
    memory raised outside the allocator (AcceleratorError "CUDA error: out of memory" in the decode, 2026-11-20)."""
    return any(cls.__name__ == "OutOfMemoryError" for cls in type(error).__mro__) or "out of memory" in str(error)


def opaque(image):
    """`image` as Pixal3D takes it when the caller does not want the background removed.

    Pixal3D uses the alpha of an image as the object mask when it is not fully opaque, and otherwise runs BiRefNet. An image
    that is already cut out keeps its own alpha; for a plain one a single pixel at 254/255 is enough to skip the matting
    (the crop then covers the whole picture). shortcut: one corner pixel is 1/255 transparent, invisible."""
    rgba = image.convert("RGBA")
    if rgba.getchannel("A").getextrema() == (255, 255):
        rgba.putpixel((0, 0), (*rgba.getpixel((0, 0))[:3], 254))
    return rgba


class Pixal3DResident:
    family = "pixal3d"

    def __init__(self, config: Config, backend: Any = None) -> None:
        self._config = config
        self._backend = backend  # the pixal3d_engine module; injected by tests
        self._engine: Any = None
        self._active: str | None = None
        self._gate = threading.Lock()
        self._job: Job | None = None
        self._stages: tuple[str, ...] = ()
        self._entered = 0

    # --- start-up -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        if self._backend is None:
            import pixal3d_engine as backend

            self._backend = backend
        import torch

        if torch.cuda.device_count() < 2:
            raise RuntimeError(f"Pixal3D needs two GPUs, {torch.cuda.device_count()} visible")
        cfg = self._config
        started = time.monotonic()
        # single=True loads the single-image pipeline straight onto the cards; it is parked before the other one is loaded.
        self._engine = self._backend.Pixal3DEngine(
            cfg.weights, cfg.dino, cfg.birefnet, cfg.moge, cfg.hub, cfg.work,
            placement=PLACEMENT, single=True, mv=False)
        self._active = "single"
        self._park("single")
        self._engine.load("mv")
        self._active = "mv"
        self._activate("single")
        self._hook_stages()
        self._baseline = {d: torch.cuda.memory_allocated(d) for d in range(torch.cuda.device_count())}
        log.info("pixal3d loaded in %.0f s: %s", time.monotonic() - started, self._engine.load_stats)

    def leaked_mib(self) -> int:
        """GPU memory still allocated beyond what the loaded pipeline holds (tensors a failed generation left behind)."""
        if not getattr(self, "_baseline", None):
            return 0
        torch = self._engine.torch
        return max((torch.cuda.memory_allocated(d) - base) // 2**20 for d, base in self._baseline.items())

    def loaded_models(self) -> list[tuple[str, int]]:
        total = sum(self._engine.vram().values()) * 2**20 if self._engine else 0
        return [("pixal3d", total)]

    def gpu_usage(self) -> list[tuple[int, int]]:
        return [(int(gpu), mib * 2**20) for gpu, mib in self._engine.vram().items()] if self._engine else []

    # --- pipeline swap ------------------------------------------------------------------------------------------

    def _flows(self, kind: str) -> dict[str, Any]:
        pipe = self._engine.pipes[kind]
        return {key: pipe.models[key] for key in FLOW_STAGES}

    def _park(self, kind: str) -> None:
        for model in self._flows(kind).values():
            model.to("cpu")
        self._engine.torch.cuda.empty_cache()

    def _activate(self, kind: str) -> None:
        """Flow models of `kind` on their cards, the other pipeline's in host RAM. Idempotent."""
        other = "mv" if kind == "single" else "single"
        self._active = None  # an interrupted swap leaves both half moved: the next call redoes it all
        self._park(other)
        for key, model in self._flows(kind).items():
            model.to(self._engine.dev[FLOW_STAGES[key]])
        self._engine.torch.cuda.empty_cache()
        self._active = kind

    # --- generation ---------------------------------------------------------------------------------------------

    def _hook_stages(self) -> None:
        engine = self._engine
        original = engine.on

        @contextmanager
        def on(pipe, stage):
            self._enter()
            # Only this stage's models stay on its card; the others of that card wait in host RAM until it ends. The
            # upscale, the final decode and the multi-view texture each need up to ~20 GB of working memory (GPU 1 ran
            # out with the other models resident, 2026-11-20). A move takes a few seconds; a reload from disk minutes.
            parked = []
            if stage in engine.dev and stage != "aux":  # background removal and MoGe are light
                for key, owner in MODEL_STAGES.items():
                    if owner != stage and engine.dev[owner] == engine.dev[stage] and key in pipe.models:
                        pipe.models[key].to("cpu")
                        parked.append((pipe.models[key], engine.dev[owner]))
                engine.torch.cuda.empty_cache()
            try:
                with original(pipe, stage) as device:
                    yield device
            finally:
                for model, device in parked:
                    model.to(device)

        engine.on = on

    def _enter(self) -> None:
        job = self._job
        if job is None or not self._stages:
            return  # load_views and the swap use the same hook outside a generation
        if job.cancelled():
            raise Cancelled
        name = self._stages[min(self._entered, len(self._stages) - 1)]
        job.progress(self._entered, len(self._stages), name)
        self._entered += 1

    def generate(self, job: Job, plan: Plan) -> tuple[str, dict]:
        """Returns (output path, stats). Raises Cancelled, or the engine's own error (out of memory included)."""
        from PIL import Image, ImageOps

        with self._gate:
            engine = self._engine
            self._stages = ()
            self._job = job
            try:
                if self._active != plan.kind:
                    job.progress(0, 1, "swap")
                    self._activate(plan.kind)
                if job.cancelled():
                    raise Cancelled

                def load(path: Path):
                    image = ImageOps.exif_transpose(Image.open(path))
                    if not plan.remove_background:
                        return opaque(image)
                    return image.convert("RGBA") if "A" in image.getbands() else image.convert("RGB")

                sampler = {"ss": plan.structure, "shape": plan.shape, "tex": plan.texture}
                options = dict(
                    seed=plan.seed, pipeline_type=plan.pipeline_type, ss=sampler["ss"], shape=sampler["shape"],
                    tex=sampler["tex"], decimation_target=plan.faces, texture_size=plan.texture_size,
                    glb_path=str(plan.output_path))
                if plan.kind == "single":
                    image = load(plan.image_path)
                    self._stages, self._entered = STAGES_SINGLE, 0
                    _, stats = engine.generate(
                        image, kind="single", fov=plan.fov_radians if plan.fov_radians else -1.0, **options)
                else:
                    frames = [(load(plan.image_path), None, "front")]
                    frames += [(load(path), None, PIXAL3D_VIEWS[name]) for name, path in plan.views]
                    views = engine.load_views(frames, camera_angle_x=plan.fov_radians)
                    self._stages, self._entered = STAGES_MV, 0
                    _, stats = engine.generate(None, kind="mv", views=views, **options)
                return str(plan.output_path), json.loads(json.dumps(stats, default=str))
            finally:
                self._stages = ()
                self._job = None
                engine.torch.cuda.empty_cache()
