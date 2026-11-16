"""Qwen-Image 2.1 engine (port of studio-sequences `moteurs/qwen_image.py`).

One call is three GPU stages, each building its own pipeline and giving its memory back before the next:

1. encode: the VAE reads the references, the Qwen3-VL text encoder reads the prompt (with the references), and the VAE
   encodes the image-to-image source. Done once for the whole batch: the `count` images differ only by their seed.
2. denoise: the DiT denoises the `count` images one after the other (seed + i), LoRA hot-loaded first.
3. decode: the VAE decodes each latent; the PNG is written and announced (`ImageEvent.image`) as soon as it is ready.

The old project ran each stage in a fresh process; one process with `release_gpu()` between the stages gives the memory
back the same way. Each model is mounted whole on the card with the most free VRAM, or streamed from the page cache when
it does not fit (serveur_ia_diffsynth.jobs.vram_limit_gib); a second card is only used as the freer choice, nothing is
split across the two.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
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
DIT_BYTES = sum(f.bytes for f in catalog.DIT_SHARDS)
ENCODER_WORK, VAE_WORK = 4 * GIB, 4 * GIB
DIT_WORK_BASE, DIT_WORK_PER_MPX = 3 * GIB, int(1.5 * GIB)
# Above this the VAE works by tiles to bound its working memory.
TILING_PIXELS = 2_500_000
TILE, TILE_STRIDE = 256, 192
PROMPT_OUTPUTS = ("prompt_embeds", "prompt_embeds_mask", "edit_image_pad_mask")
POOL_NAMES = {"text_encoder": "qwen_image_21_text_encoder", "dit": "qwen_image_21_dit", "vae": "qwen_image_21_vae"}


@dataclass(slots=True)
class Encoded:
    """What the encode stage hands to the denoise stage (CPU tensors)."""

    positive: dict[str, Any]
    negative: dict[str, Any]  # empty without guidance
    edit_latents: Any
    start_latents: Any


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


def _cpu(value):
    return None if value is None else [v.detach().cpu() for v in value] if isinstance(value, list) else value.detach().cpu()


# --- engine ---------------------------------------------------------------------------------------------------------


class QwenImageEngine:
    family = "qwen"
    model_ids = (catalog.MODEL,)

    def __init__(self, paths: ModelPaths) -> None:
        self._paths = paths
        self._weights: dict[Any, Path] = {}
        self._dit: list[Path] = []
        self._processor_dir: Path | None = None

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
        references, start = self._read_inputs(plan)
        encoded = self._encode(job, references, start)
        del references, start
        latents = self._denoise(job, encoded)
        del encoded
        images = self._decode(job, latents)
        return GenerationOutput(tuple(images), job.metrics)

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
        """A pipeline holding only the components `names`, each placed for the free VRAM of the freest card."""
        import time

        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline

        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        index = max(range(len(free)), key=free.__getitem__)
        torch.cuda.set_device(index)
        # An explicit index: a bare 'cuda' is resolved to GPU 0 by safetensors.
        device = f"cuda:{index}"
        files = {
            "text_encoder": ([self._weights[f] for f in catalog.TEXT_ENCODER], TEXT_ENCODER_BYTES, ENCODER_WORK),
            "dit": (self._dit, DIT_BYTES, dit_work),
            "vae": ([self._weights[catalog.VAE]], catalog.VAE.bytes, VAE_WORK),
        }
        pipe = QwenImage21Pipeline(device=device, torch_dtype=torch.bfloat16)
        available = free[index]
        started = time.monotonic()
        for name in names:
            paths, size, work = files[name]
            limit = vram_limit_gib(size, work, available, margin_bytes=VRAM_MARGIN)
            if limit is None:
                available -= size  # mounted whole: what is left is for the next component
            chosen = [str(p) for p in paths]
            config = ModelConfig(path=chosen if len(chosen) > 1 else chosen[0], **placement_config(limit is None, device))
            pool = pipe.download_and_load_models([config], vram_limit=limit)
            model = pool.fetch_model(POOL_NAMES[name])
            if model is None:
                raise RuntimeError(f"DiffSynth did not recognise the files of {name} as Qwen-Image-2.1: {chosen}")
            setattr(pipe, name, model)
            job.metrics.setdefault("placement", {})[f"{stage}.{name}"] = {
                "device": index, "mode": "whole" if limit is None else "streamed"}
            log.info("%s.%s on cuda:%d (%s)", stage, name, index, "whole" if limit is None else "streamed")
            del pool
        job.metrics.setdefault("load_s", {})[stage] = round(time.monotonic() - started, 1)
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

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
                pipe.processor = AutoProcessor.from_pretrained(str(self._processor_dir))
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
                pipe.load_models_to_device([])
                return Encoded(
                    positive={k: _cpu(positive.get(k)) for k in PROMPT_OUTPUTS},
                    negative={k: _cpu(negative.get(k)) for k in PROMPT_OUTPUTS} if plan.guidance != 1.0 else {},
                    edit_latents=_cpu(shared.get("edit_latents")), start_latents=_cpu(start_latents))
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
                pipe.load_models_to_device([])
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
        """The denoising loop of QwenImage21Pipeline.__call__ without its decode; returns the latents on the CPU."""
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
        return shared["latents"].detach().cpu()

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
                pipe.load_models_to_device([])
            finally:
                self._unmount(pipe)
                pipe = decoded = None  # noqa: F841
                release_gpu()
        return images
