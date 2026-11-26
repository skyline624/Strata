"""Qwen-Image 2.1 engine (port of studio-sequences `moteurs/qwen_image.py`).

The encoder, DiT and VAE run in separate stages. Models that fit can stay
on the GPUs reserved by the brain and be reused across stages and requests.
Large stages keep the streamed placement when they cannot fit whole.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from serveur_ia_diffsynth.jobs import GIB, Job, peak_memory, placement_config, release_gpu, vram_limit_gib
from serveur_ia_diffsynth.lora import apply_lora
from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_diffsynth.native.lora_state import alpha_metadonnees, normaliser_etat_lora
from serveur_ia_diffsynth.runtime import check_weights, install_patches, require_cuda, warm_budget_bytes, warm_page_cache
from serveur_ia_engine.proto.image.v1 import image_pb2

from . import catalog
from .engine_base import GenerationOutput
from .plan import MAX_COUNT, GenerationPlan, image_name

log = logging.getLogger("serveur_ia_image")

VRAM_MARGIN = int(1.5 * GIB)
# Components: name -> (files, DiffSynth model-pool name, weight bytes, working memory while it computes). Working
# memory is the old project's estimate, to re-fit on the "peak_vram_gib" metric.
TEXT_ENCODER_BYTES = sum(f.bytes for f in catalog.TEXT_ENCODER)
ENCODER_WORK, VAE_WORK = 4 * GIB, 4 * GIB
DIT_WORK_BASE, DIT_WORK_PER_MPX = 3 * GIB, int(1.5 * GIB)
# Above this the VAE works by tiles to bound its working memory.
TILING_PIXELS = 2_500_000
TILE, TILE_STRIDE = 256, 192
PROMPT_OUTPUTS = ("prompt_embeds", "prompt_embeds_mask", "edit_image_pad_mask")
POOL_NAMES = {"text_encoder": "qwen_image_21_text_encoder", "dit": "qwen_image_21_dit", "vae": "qwen_image_21_vae"}


@dataclass(slots=True)
class Encoded:
    """What the encode stage hands to the denoise stage."""

    positive: dict[str, Any]
    negative: dict[str, Any]  # empty without guidance
    edit_latents: Any
    start_latents: Any


@dataclass(slots=True)
class Resident:
    model: Any
    device: int
    size: int


@dataclass(frozen=True, slots=True)
class Placement:
    device: int
    evict: tuple[str, ...]
    streamed: bool = False


def choose_placement(free: list[int], resident: dict[str, Resident], needed: dict[str, int], work: int) -> Placement:
    """Prefer reusing whole models and minimize weight transfers when a whole stage fits."""
    whole: list[tuple[int, int, int, Placement]] = []
    streamed: list[tuple[int, Placement]] = []
    for device, available in enumerate(free):
        local = {name: model for name, model in resident.items() if model.device == device}
        missing = sum(size for name, size in needed.items() if name not in local)
        removable = [name for name in local if name not in needed]
        for count in range(len(removable) + 1):
            for evict in combinations(removable, count):
                freed = sum(local[name].size for name in evict)
                headroom = available + freed - missing - work - VRAM_MARGIN
                if headroom >= 0:
                    whole.append((missing + freed, -headroom, device, Placement(device, evict)))

        # Streaming uses the card with the most room after its resident weights are released.
        streamed.append((available + sum(model.size for model in local.values()), Placement(device, tuple(local), True)))

    return min(whole, key=lambda choice: choice[:3])[3] if whole else max(streamed, key=lambda choice: choice[0])[1]


# --- decisions without a GPU (tested) -------------------------------------------------------------------------------


def dit_work_bytes(plan: GenerationPlan) -> int:
    """Working memory of the DiT: DiffSynth resizes each reference to the surface of the image produced, so each adds as
    many tokens."""
    mpx = plan.pixels * (1 + len(plan.references)) / 1_000_000
    return DIT_WORK_BASE + int(DIT_WORK_PER_MPX * mpx)


def start_from(scheduler, steps: int, strength: float, shift_len: int, start, noise):
    """Image-to-image: the schedule starts at `strength` (same number of steps over a shorter interval, like ComfyUI's
    `denoise`) and the latents of the start image are noised to its first instant."""
    if tuple(start.shape) != tuple(noise.shape):
        raise RuntimeError(f"the encoded start image {tuple(start.shape)} does not match the image to produce {tuple(noise.shape)}")
    scheduler.set_timesteps(steps, denoising_strength=strength, dynamic_shift_len=shift_len)
    return scheduler.add_noise(start.to(dtype=noise.dtype, device=noise.device), noise, scheduler.timesteps[0])


def fit_start(image, width: int, height: int):
    """The start image centre-cropped to the proportions asked, then scaled to them (RGBA, like the VAE reads it)."""
    from PIL import Image, ImageOps

    return ImageOps.fit(image.convert("RGBA"), (width, height), method=Image.Resampling.LANCZOS)


def write_png(image, path: Path) -> None:
    """Atomic write; the native RGBA output is kept unless it is fully opaque (then RGB, same picture, smaller file)."""
    if image.getchannel("A").getextrema()[0] == 255:
        image = image.convert("RGB")
    temp = path.with_name(f".{path.name}.part")
    try:
        image.save(temp, format="PNG")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _to(value, device):
    return None if value is None else [v.to(device) for v in value] if isinstance(value, list) else value.to(device)


# --- engine ---------------------------------------------------------------------------------------------------------


class QwenImageEngine:
    family = "qwen"
    model_ids = (catalog.MODEL,)

    def __init__(self, paths: ModelPaths) -> None:
        self._paths = paths
        self._weights: dict[Any, Path] = {}
        self._dit: list[Path] = []
        self._processor_dir: Path | None = None
        self._processor = None
        self._resident: dict[str, Resident] = {}

    # --- lifecycle -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        from serveur_ia_diffsynth.native import chargement_direct

        self._weights = check_weights(self._paths, catalog.WEIGHTS)
        self._dit = catalog.resolve_dit(self._paths)
        for path in self._dit:
            chargement_direct.entete(str(path))
        require_cuda(1)
        install_patches()
        self._processor_dir = self._paths.resolve_dir(catalog.PROCESSOR)
        # Offline and without the Hub: a generation never downloads anything.
        for name, value in (("DIFFSYNTH_SKIP_DOWNLOAD", "True"), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
            os.environ.setdefault(name, value)
        order = [*self._dit, *(self._weights[f] for f in catalog.TEXT_ENCODER), self._weights[catalog.VAE]]
        read = warm_page_cache(order, warm_budget_bytes())
        log.info("page cache warmed with %.1f GiB", read / GIB)

    def loaded_models(self) -> list[tuple[str, int]]:
        return [(catalog.MODEL, 0)]

    def models(self) -> list[image_pb2.ImageModelInfo]:
        return [image_pb2.ImageModelInfo(id=catalog.MODEL, image_to_image=True, loras=True, max_count=MAX_COUNT)]

    # --- call ----------------------------------------------------------------------------------------------------

    def generate(self, job: Job) -> GenerationOutput:
        plan = job.plan
        job.metrics.update(
            engine="qwen", steps=plan.steps, count=plan.count, size=[plan.width, plan.height], guidance=plan.guidance,
            image_to_image=plan.start is not None, references=[r.role or "reference" for r in plan.references],
            loras=len(plan.loras))
        try:
            references, start = self._read_inputs(plan)
            encoded = self._encode(job, references, start)
            del references, start
            latents = self._denoise(job, encoded)
            del encoded
            images = self._decode(job, latents)
            return GenerationOutput(tuple(images), job.metrics)
        except BaseException:
            try:
                self._discard(tuple(self._resident))
            except Exception:
                log.warning("could not release Qwen's resident models after failure", exc_info=True)
            raise

    @staticmethod
    def _read_inputs(plan: GenerationPlan):
        from PIL import Image

        def read(path: Path):
            try:
                with Image.open(path) as opened:
                    return opened.convert("RGBA")
            except OSError as error:  # PIL.UnidentifiedImageError is one
                raise ValueError(f"cannot read the image {path.name}: {error}") from error

        references = [read(r.path) for r in plan.references]
        start = fit_start(read(plan.start), plan.width, plan.height) if plan.start else None
        return references, start

    # --- pipeline ------------------------------------------------------------------------------------------------

    def _pipeline(self, job: Job, stage: str, names: list[str], dit_work: int = 0):
        """Build the stage around resident models and load only the missing components."""
        import time

        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline

        class StagePipeline(QwenImage21Pipeline):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.resident_names: set[str] = set()

            def load_models_to_device(self, model_names):
                # DiffSynth normally offloads the other children on every stage transition.
                super().load_models_to_device([*dict.fromkeys([*model_names, *self.resident_names])])

        files = {
            "text_encoder": ([self._weights[f] for f in catalog.TEXT_ENCODER], TEXT_ENCODER_BYTES, ENCODER_WORK),
            "dit": (self._dit, sum(path.stat().st_size for path in self._dit), dit_work),
            "vae": ([self._weights[catalog.VAE]], catalog.VAE.bytes, VAE_WORK),
        }
        free = [torch.cuda.mem_get_info(i)[0] for i in self._devices()]
        needed = {name: files[name][1] for name in names}
        work = max(files[name][2] for name in names)
        placement = choose_placement(free, self._resident, needed, work)
        index = placement.device
        torch.cuda.set_device(index)
        device = f"cuda:{index}"
        started = time.monotonic()
        self._discard((*placement.evict, *(name for name in names
                                          if name in self._resident and self._resident[name].device != index)))
        available = torch.cuda.mem_get_info(index)[0]
        pipe = StagePipeline(device=device, torch_dtype=torch.bfloat16)
        try:
            for name in names:
                paths, size, _ = files[name]
                cached = self._resident.get(name)
                if cached is not None:
                    model, mode = cached.model, "resident"
                    pipe.resident_names.add(name)
                else:
                    limit = vram_limit_gib(size, work, available, margin_bytes=VRAM_MARGIN)
                    chosen = [str(p) for p in paths]
                    config = ModelConfig(path=chosen if len(chosen) > 1 else chosen[0],
                                         **placement_config(limit is None, device))
                    pool = pipe.download_and_load_models([config], vram_limit=limit)
                    model = pool.fetch_model(POOL_NAMES[name])
                    if model is None:
                        raise RuntimeError(f"DiffSynth did not recognise the files of {name} as Qwen-Image-2.1: {chosen}")
                    if limit is None:
                        available -= size
                        # Stages that stream a component release their transient allocations at the end.
                        if not placement.streamed:
                            pipe.resident_names.add(name)
                            self._resident[name] = Resident(model, index, size)
                    mode = "whole" if limit is None else "streamed"
                setattr(pipe, name, model)
                job.metrics.setdefault("placement", {})[f"{stage}.{name}"] = {"device": index, "mode": mode}
                log.info("%s.%s on cuda:%d (%s)", stage, name, index, mode)

            pipe.vram_management_enabled = pipe.check_vram_management_state()
            return pipe
        except BaseException:
            pipe.resident_names.clear()
            pipe.vram_management_enabled = pipe.check_vram_management_state()
            self._unmount(pipe)
            raise
        finally:
            job.metrics.setdefault("load_s", {})[stage] = round(time.monotonic() - started, 3)

    def _discard(self, names: tuple[str, ...]) -> None:
        if not names:
            return

        import torch
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline

        for name in dict.fromkeys(names):
            entry = self._resident.pop(name, None)
            if entry is not None:
                with torch.cuda.device(entry.device):
                    holder = QwenImage21Pipeline(device=f"cuda:{entry.device}", torch_dtype=torch.bfloat16)
                    setattr(holder, name, entry.model)
                    holder.vram_management_enabled = holder.check_vram_management_state()
                    self._unmount(holder)
                    del holder, entry
        release_gpu()

    @staticmethod
    def _unmount(pipe) -> None:
        """Offload the models of a stage before its pipeline is dropped, also after a cancel or a failure: dropping a
        mounted DiT corrupted the CUDA context (illegal memory access at the next sync) and left ~14 GiB taken."""
        if pipe is None:
            return
        try:
            pipe.load_models_to_device([])
        except Exception:  # noqa: BLE001 - best effort, the original error is the one to report
            log.warning("could not offload the models of the stage", exc_info=True)

    @staticmethod
    def _devices() -> tuple[int, ...]:
        import torch

        return tuple(range(torch.cuda.device_count()))

    # --- stage 1: encode -----------------------------------------------------------------------------------------

    def _encode(self, job: Job, references: list, start) -> Encoded:
        import torch
        from diffsynth.pipelines.qwen_image_21 import (
            QwenImage21Unit_EditImageEmbedder, QwenImage21Unit_PromptEmbedder, QwenImage21Unit_ShapeChecker,
        )
        from transformers import AutoProcessor

        plan = job.plan
        names = ["text_encoder"] + (["vae"] if references or start is not None else [])
        with job.stage("encode"), torch.no_grad(), peak_memory(job, self._devices()):
            pipe = shared = positive = negative = None
            try:
                pipe = self._pipeline(job, "encode", names)
                if self._processor is None:
                    self._processor = AutoProcessor.from_pretrained(str(self._processor_dir))
                pipe.processor = self._processor
                shared = {
                    "cfg_scale": plan.guidance, "edit_image": references or None, "height": plan.height,
                    "width": plan.width, "tiled": False, "tile_size": TILE, "tile_stride": TILE_STRIDE,
                }
                positive, negative = {"prompt": plan.prompt}, {"negative_prompt": plan.negative_prompt or " "}
                # Unit by unit, as DiffSynth runs them: the VAE (references), then the text encoder.
                for unit in (QwenImage21Unit_ShapeChecker(), QwenImage21Unit_EditImageEmbedder(), QwenImage21Unit_PromptEmbedder()):
                    shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
                job.check()
                start_latents = None
                if start is not None:
                    pipe.load_models_to_device(["vae"])
                    start_latents = pipe.vae.encode(
                        pipe.preprocess_image(start), tiled=plan.pixels > TILING_PIXELS, tile_size=TILE, tile_stride=TILE_STRIDE)
                return Encoded(
                    positive={k: positive.get(k) for k in PROMPT_OUTPUTS},
                    negative={k: negative.get(k) for k in PROMPT_OUTPUTS} if plan.guidance != 1.0 else {},
                    edit_latents=shared.get("edit_latents"), start_latents=start_latents)
            finally:
                self._unmount(pipe)
                pipe = shared = positive = negative = start_latents = None  # noqa: F841
                release_gpu()

    # --- stage 2: denoise ----------------------------------------------------------------------------------------

    def _denoise(self, job: Job, encoded: Encoded) -> list:
        import torch

        plan = job.plan
        pipe = None
        with peak_memory(job, self._devices()):
            try:
                job.enter("denoise", plan.total_steps)
                pipe = self._pipeline(job, "denoise", ["dit"], dit_work_bytes(plan))
                for lora in plan.loras:
                    apply_lora(pipe, lora.path, lora.weight, normalize=normaliser_etat_lora, alpha_of=alpha_metadonnees,
                               label="Qwen-Image DiT")
                advance = job.steps(plan.total_steps)  # reports every step of the whole batch, then checks for cancel
                latents = []
                with torch.no_grad():
                    for seed in plan.seeds:
                        latents.append(self._denoise_one(pipe, plan, encoded, seed, advance))
                if plan.loras:
                    pipe.clear_lora(verbose=0)
                job.leave()
            except BaseException:
                job.abort()
                raise
            finally:
                self._unmount(pipe)
                pipe = advance = None  # noqa: F841
                release_gpu()
        return latents

    @staticmethod
    def _denoise_one(pipe, plan: GenerationPlan, encoded: Encoded, seed: int, advance) -> Any:
        """The denoising loop of QwenImage21Pipeline.__call__ without its decode; keeps the latents on the denoising device."""
        from diffsynth.pipelines.qwen_image_21 import (
            QwenImage21Unit_InputImageEmbedder, QwenImage21Unit_KVCacheInitializer, QwenImage21Unit_NoiseInitializer,
        )

        shared = {
            "cfg_scale": plan.guidance, "height": plan.height, "width": plan.width, "seed": seed, "rand_device": "cpu",
            "use_kv_cache": True, "edit_latents": _to(encoded.edit_latents, pipe.device),
        }
        positive = {k: _to(v, pipe.device) for k, v in encoded.positive.items()}
        negative = {k: _to(v, pipe.device) for k, v in encoded.negative.items()}
        for unit in (QwenImage21Unit_NoiseInitializer(), QwenImage21Unit_InputImageEmbedder(), QwenImage21Unit_KVCacheInitializer()):
            shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
        shape = shared["latents"].shape
        if encoded.start_latents is None:
            pipe.scheduler.set_timesteps(plan.steps, dynamic_shift_len=shape[2] * shape[3])
        else:
            shared["latents"] = start_from(
                pipe.scheduler, plan.steps, plan.strength, shape[2] * shape[3], encoded.start_latents, shared["latents"])
        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for step, instant in enumerate(advance(pipe.scheduler.timesteps)):
            instant = instant.reshape(1).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise = pipe.cfg_guided_model_fn(
                pipe.model_fn, plan.guidance, shared, positive, negative, **models, timestep=instant, progress_id=step)
            shared["latents"] = pipe.step(pipe.scheduler, progress_id=step, noise_pred=noise, **shared)
        return shared["latents"].detach()

    # --- stage 3: decode -----------------------------------------------------------------------------------------

    def _decode(self, job: Job, latents: list) -> list[image_pb2.GeneratedImage]:
        import torch

        plan = job.plan
        images: list[image_pb2.GeneratedImage] = []
        with job.stage("decode", plan.count), torch.no_grad(), peak_memory(job, self._devices()):
            pipe = None
            try:
                pipe = self._pipeline(job, "decode", ["vae"])
                pipe.load_models_to_device(["vae"])
                for index, (latent, seed) in enumerate(zip(latents, plan.seeds, strict=True)):
                    decoded = pipe.vae.decode(
                        latent.to(device=pipe.device, dtype=pipe.torch_dtype), tiled=plan.pixels > TILING_PIXELS,
                        tile_size=TILE, tile_stride=TILE_STRIDE)
                    image = pipe.vae_output_to_image(decoded).convert("RGBA")
                    path = plan.output_dir / image_name(index, seed)
                    write_png(image, path)
                    done = image_pb2.GeneratedImage(path=str(path), width=image.width, height=image.height, seed=seed)
                    images.append(done)
                    job.emit(image_pb2.ImageEvent(image=done))
                    if index + 1 < plan.count:
                        job.report(index + 1, plan.count, "decode")
                        job.check()
            finally:
                self._unmount(pipe)
                pipe = decoded = None  # noqa: F841
                release_gpu()
        return images
