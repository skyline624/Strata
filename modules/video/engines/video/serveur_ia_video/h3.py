"""MiniMax H3 engine: encode, denoise, decode, mux on DiffSynth 2.1.8 (port of studio-sequences `h3_diffsynth.py`).

One call is three GPU stages, each building its own pipeline and giving all its memory back before the next
(the old project did it with one process per stage; here it is `release_gpu()`):

1. encode: the VAEs prepare the references, then the Qwen3-VL encoder (25 GiB, more than one card) reads the prompt
   with the guide images / references. With two cards its layers are split across them (RepartitionEncodeurH3).
2. denoise + decode: DiT (19.5 GiB) split across the two cards (tensor parallel, else by blocks), the VAEs each on
   their card; the prompt embeddings of stage 1 replace the encoder. Without two free cards DiffSynth streams the
   models on one card.
3. mux: the MP4 is written (video + audio); a continuation is cut at the joint (finish.py).

Any out-of-memory in a split placement retries that stage once on the native single-card path.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from pathlib import Path
from typing import Any

from serveur_ia_engine.proto.video.v1 import video_pb2

from . import finish, media
from .catalog import (
    H3_AUDIO_VAE, H3_DIT_FL2VA, H3_DIT_REF2VA, H3_FILES, H3_MODEL, H3_PROCESSOR, H3_TEXT_ENCODER, H3_TURBO_LORA,
    H3_TURBO_MODEL, H3_VIDEO_VAE,
)
from .engine_base import ALL_MODES, GenerationOutput, probe_previous
from serveur_ia_diffsynth.jobs import GIB, Job, peak_memory, placement_config, release_gpu, to_cpu, vram_limit_gib
from serveur_ia_diffsynth.lora import apply_lora
from serveur_ia_diffsynth.models import ModelFile, ModelPaths
from serveur_ia_diffsynth.native.h3_multi_gpu import (
    MODES_H3, PlacementEncodeurH3, PlacementH3, RepartitionEncodeurH3, RepartitionH3, RepartitionIndisponible,
    choisir_placement, choisir_placement_encodeur, deplacer, relever_cartes,
)
from serveur_ia_diffsynth.native.lora_state import alpha_metadonnees, normaliser_etat_lora
from serveur_ia_diffsynth.runtime import check_weights, install_patches, require_cuda, warm_budget_bytes, warm_page_cache
from .plan import FPS, GenerationPlan, H3_GRID

log = logging.getLogger("serveur_ia_video")

# Working memory of each model while it computes, on top of its weights.
ENCODER_MARGIN = 4 * GIB
DIT_MARGIN = 6 * GIB
VAE_MARGIN = 6 * GIB
VRAM_MARGIN = int(1.5 * GIB)
# References that carry sound keep it, except for these roles (a structure / style clip's sound is not wanted).
SILENT_ROLES = ("structure", "style")


class _EncodingDone(Exception):
    """Stops the pipeline as soon as the prompt unit is reached: stage 1 has no denoising."""


def reference_video_size(width: int, height: int) -> dict[str, int]:
    """Reference videos at the output size. H3 would take them to 768 px on the short side (up to 768x1344): a
    1280x720 reference becomes 1344x768, three times the area of a 768x448 output, and every denoising step several
    times slower."""
    return {"ref_video_short_edge": min(width, height), "ref_video_max_pixels": width * height}


def reference_kind(path: Path, role: str) -> str:
    """DiffSynth reference type of a file: image, video, video_audio (sound kept) or audio."""
    suffix = path.suffix.lower()
    if suffix in media.IMAGE_EXTENSIONS:
        return "image"
    if suffix in media.AUDIO_EXTENSIONS:
        return "audio"
    if suffix in media.VIDEO_EXTENSIONS:
        return "video_audio" if role not in SILENT_ROLES and media.probe(path).has_audio else "video"
    raise ValueError(f"unsupported reference file type: {path.name}")


class H3Engine:
    family = "h3"
    model_ids = (H3_MODEL,)

    def __init__(self, paths: ModelPaths, placement: str | None = None) -> None:
        self._paths = paths
        self._placement = placement or os.environ.get("SERVEURIA_VIDEO_PLACEMENT", "auto")
        if self._placement not in MODES_H3:
            raise ValueError(f"SERVEURIA_VIDEO_PLACEMENT must be one of {MODES_H3}, got {self._placement!r}")
        self._processor = None
        self._processor_dir: Path | None = None
        self._files: dict[ModelFile, Path] = {}
        self._used_split = False

    # --- lifecycle -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        from transformers import AutoProcessor

        media.require_ffmpeg()
        self._files = check_weights(self._paths, H3_FILES)
        require_cuda(2)
        install_patches()
        self._processor_dir = self._paths.resolve_dir(H3_PROCESSOR)
        self._processor = AutoProcessor.from_pretrained(self._processor_dir)  # fails now, not on the first call
        # Every call reads the encoder and the VAEs, and the FL2VA DiT unless references ask for REF2VA.
        order = [H3_TEXT_ENCODER, H3_VIDEO_VAE, H3_AUDIO_VAE, H3_DIT_FL2VA, H3_DIT_REF2VA]
        read = warm_page_cache([self._files[f] for f in order], warm_budget_bytes())
        log.info("page cache warmed with %.1f GiB", read / GIB)

    def loaded_models(self) -> list[tuple[str, int]]:
        # Weights are mounted per stage and released after it: nothing stays on the cards between two calls.
        return [(H3_MODEL, 0)]

    def models(self) -> list[video_pb2.VideoModelInfo]:
        return [video_pb2.VideoModelInfo(id=H3_MODEL, modes=list(ALL_MODES), frame_grid=H3_GRID.label,
                                          default_fps=FPS, turbo=True, loras=True)]

    # --- call ----------------------------------------------------------------------------------------------------

    def generate(self, job: Job) -> GenerationOutput:
        plan = job.plan
        turbo_path = self._turbo_path() if plan.turbo else None
        job.metrics.update(engine="h3", placement_mode=self._placement, turbo=plan.turbo, steps=plan.steps,
                           rendered_frames=plan.rendered_frames, overlap=plan.overlap, loras=len(plan.loras))
        inputs = self._pipeline_inputs(plan)
        embeddings, references = self._staged(job, "encode", lambda native: self._encode(job, inputs, native))
        video, audio, rate = self._staged(
            job, "denoise", lambda native: self._denoise(job, inputs, embeddings, references, turbo_path, native))
        del embeddings, references
        with job.stage("mux"):
            self._mux(job, video, audio, rate)
        return GenerationOutput(plan.width, plan.height, plan.output_frames, FPS, plan.seed, job.metrics)

    def _turbo_path(self) -> Path:
        path = self._paths.find(H3_TURBO_LORA)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"the Turbo LoRA ({H3_TURBO_MODEL}) is not downloaded")
        return path

    def _staged(self, job: Job, name: str, run):
        """Run a stage; if a split placement runs out of memory, free everything and redo it on one card."""
        self._used_split = False
        try:
            return run(self._placement == "mono")
        except (_oom(), RepartitionIndisponible) as error:
            failure = error
        if not self._used_split:
            raise failure
        log.warning("%s: split placement failed (%s: %s); retrying on one card",
                    name, type(failure).__name__, failure)
        job.metrics.setdefault("fallbacks", []).append({"stage": name, "reason": f"{type(failure).__name__}: {failure}"})
        failure = None
        release_gpu()
        return run(True)

    # --- inputs --------------------------------------------------------------------------------------------------

    def _pipeline_inputs(self, plan: GenerationPlan) -> dict[str, Any]:
        """Arguments of the DiffSynth pipeline shared by the stages, media read from disk."""
        from PIL import Image

        inputs: dict[str, Any] = {
            "prompt": plan.prompt, "height": plan.height, "width": plan.width, "num_frames": plan.rendered_frames,
            "num_inference_steps": plan.steps, "seed": plan.seed, "cfg_scale": plan.guidance,
        }
        if plan.guidance > 1.0 and plan.negative_prompt:
            inputs["negative_prompt"] = plan.negative_prompt
        keyframes, indices = [], []
        for path, index in ((plan.first_frame, 0), (plan.last_frame, -1)):
            if path is not None:
                with Image.open(path) as image:
                    keyframes.append(image.convert("RGB"))
                indices.append(index)
        if keyframes:
            inputs["keyframes"], inputs["keyframe_indices"] = keyframes, indices
        references = self._references(plan)
        inputs["references"] = references or None
        if references:
            inputs.update(reference_video_size(plan.width, plan.height))
        seconds = plan.rendered_frames / FPS
        if plan.continue_from is not None:
            # The last frames kept from the previous sequence open the render, in order; the model inherits their
            # position and motion and regenerates the rest.
            previous_frames = probe_previous(plan.continue_from)
            window = media.read_frames(plan.continue_from, previous_frames - plan.overlap, plan.overlap)
            if len(window) < plan.overlap:
                raise ValueError(f"cannot read the end of {plan.continue_from.name}")
            size = (plan.width, plan.height)
            inputs["retake_video"] = [im if im.size == size else im.resize(size, Image.LANCZOS) for im in window]
            if plan.audio_path is None and media.probe(plan.continue_from).has_audio:
                audio, rate = media.audio_tensor(plan.continue_from, (previous_frames - plan.overlap) / FPS,
                                                 plan.overlap / FPS)
                inputs["retake_audio"], inputs["retake_audio_sample_rate"] = audio, rate
        if plan.audio_path is not None:
            # Imposed music: no audio region to regenerate, the picture follows the sound. Second 0 of the file is the
            # first frame of the output, so a continuation's overlap is preceded by silence.
            audio, rate = media.audio_tensor(plan.audio_path, -plan.overlap / FPS, seconds)
            inputs["retake_audio"], inputs["retake_audio_sample_rate"] = audio, rate
        return inputs

    def _references(self, plan: GenerationPlan) -> list[dict[str, Any]]:
        import torch
        from PIL import Image

        seconds = plan.rendered_frames / FPS
        entries: list[dict[str, Any]] = []
        for ref in plan.references:
            kind = reference_kind(ref.path, ref.role)
            if kind == "image":
                with Image.open(ref.path) as image:
                    entries.append({"type": "image", "image": image.convert("RGB")})
                continue
            entry: dict[str, Any] = {"type": kind}
            if kind in ("video", "video_audio"):
                entry["video"] = media.read_frames(ref.path, 0, plan.rendered_frames)
            if kind in ("audio", "video_audio"):
                samples, rate = media.read_audio(ref.path, 0.0, seconds)
                entry["audio"], entry["sample_rate"] = torch.from_numpy(samples), rate
            entries.append(entry)
        return entries

    # --- pipeline ------------------------------------------------------------------------------------------------

    def _pipeline(self, job: Job, stage: str, components: list[tuple[str, ModelFile, int]], *,
                  dit_plan: PlacementH3 | None = None, encoder_plan: PlacementEncodeurH3 | None = None):
        """A pipeline holding only `components` ((name, file, working margin)), each at its placement.

        `dit_plan`: the DiT and VAEs are mounted by the split classes afterwards, so DiffSynth only registers them.
        `encoder_plan`: same for the text encoder, which is mounted once the VAEs are done."""
        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline

        free = torch.cuda.mem_get_info()[0]
        device = f"cuda:{torch.cuda.current_device()}"
        pipe = MiniMaxH3Pipeline(device=device, torch_dtype=torch.bfloat16)
        started = time.monotonic()
        for name, file, margin in components:
            path = self._files[file]
            resident = dit_plan is not None or (encoder_plan is not None and name == "text_encoder")
            if resident:
                config = placement_config(False, device)
                limit = 0
            else:
                limit = vram_limit_gib(path.stat().st_size, margin, free, margin_bytes=VRAM_MARGIN)
                config = placement_config(limit is None, device)
            pool = pipe.download_and_load_models([ModelConfig(path=str(path), **config)], vram_limit=limit)
            setattr(pipe, name, pool.fetch_model(f"minimax_h3_{name}"))
            del pool
        if dit_plan is not None:
            pipe._split_state = self._split(pipe, dit_plan, job)
        job.metrics.setdefault("load_s", {})[stage] = round(time.monotonic() - started, 1)
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    def _split(self, pipe, plan: PlacementH3, job: Job):
        """Tensor-parallel DiT if the plan asks for it; an unexpected structure falls back to the block split."""
        if plan.mode == "tensoriel":
            from serveur_ia_diffsynth.native.h3_tensoriel import TensorielH3

            try:
                return TensorielH3(pipe, plan)
            except RepartitionIndisponible as error:
                plan = dataclasses.replace(plan, mode="reparti")
                job.metrics["placement_note"] = f"tensor parallel unavailable: {error}"
        job.metrics["placement"] = {"mode": plan.mode, "gpus": [plan.principal, plan.secondaire]}
        return RepartitionH3(pipe, plan)

    def _load_processor(self, pipe) -> None:
        pipe.processor = self._processor
        pipe.tokenizer = self._processor.tokenizer

    def _vaes(self) -> list[tuple[str, ModelFile, int]]:
        return [("video_vae", H3_VIDEO_VAE, VAE_MARGIN), ("audio_vae", H3_AUDIO_VAE, VAE_MARGIN)]

    # --- stage 1: encode -----------------------------------------------------------------------------------------

    def _encode(self, job: Job, inputs: dict[str, Any], native: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        import torch

        plan = job.plan
        with job.stage("encode"), torch.no_grad():
            encoder_plan = None
            if not native:
                encoder_plan = choisir_placement_encodeur(
                    relever_cartes(), encodeur=self._files[H3_TEXT_ENCODER].stat().st_size,
                    principal=torch.cuda.current_device(), mode=self._placement, gpu=None, marge_vram=VRAM_MARGIN)
            self._used_split = encoder_plan is not None
            if encoder_plan is not None:
                torch.cuda.set_device(encoder_plan.principal)
                job.metrics["encoder_placement"] = encoder_plan.en_dict()
            components = [("text_encoder", H3_TEXT_ENCODER, ENCODER_MARGIN)]
            if plan.references:
                components += self._vaes()
            devices = (encoder_plan.principal, encoder_plan.secondaire) if encoder_plan else (torch.cuda.current_device(),)
            split = None
            with peak_memory(job, devices):
                try:
                    pipe = self._pipeline(job, "encode", components, encoder_plan=encoder_plan)
                    self._load_processor(pipe)
                    arguments, references = self._encoder_arguments(pipe, inputs, plan)
                    if encoder_plan is not None:
                        pipe.load_models_to_device([])  # the VAEs give their place back
                        split = RepartitionEncodeurH3(pipe, encoder_plan)
                    job.check()
                    embeddings = self._embed(pipe, arguments)
                finally:
                    if split is not None:
                        split.fermer()
                    pipe = arguments = split = None  # noqa: F841 - drop every reference before the release
                    release_gpu()
        return embeddings, references

    def _encoder_arguments(
        self, pipe, inputs: dict[str, Any], plan: GenerationPlan,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Prepare prompt inputs and keep the reference latents on CPU for denoising."""
        from diffsynth.pipelines.minimax_h3_audio_video import (
            MiniMaxH3Unit_NoiseInitializer, MiniMaxH3Unit_PromptEmbedder, MiniMaxH3Unit_ReferenceEncoder,
            MiniMaxH3Unit_ShapeChecker,
        )

        captured: dict[str, Any] = {}
        references: dict[str, Any] = {}

        class _CaptureReferences(MiniMaxH3Unit_ReferenceEncoder):
            def process(self, pipe, **arguments):
                encoded = super().process(pipe, **arguments)
                if encoded:
                    references.update(to_cpu(encoded))
                    # Only the prompt encoder needs the prepared source pixels.
                    for block in references["ref_blocks"]:
                        block.pop("prepared_frames", None)
                        block.pop("prepared_image", None)
                return encoded

        class _Capture(MiniMaxH3Unit_PromptEmbedder):
            def process(self, pipe, prompt, **arguments):  # noqa: ARG002
                captured.update(prompt=prompt, **arguments)
                raise _EncodingDone

        pipe.units = [MiniMaxH3Unit_ShapeChecker(), MiniMaxH3Unit_NoiseInitializer()]
        if plan.references:
            pipe.units.append(_CaptureReferences())
        pipe.units.append(_Capture())
        stage1 = {k: v for k, v in inputs.items() if k not in ("retake_video", "retake_audio", "retake_audio_sample_rate")}
        try:
            pipe(**stage1)
        except _EncodingDone:
            pass
        arguments = to_cpu(dict(captured))
        captured.clear()  # otherwise the reference tensors stay on the GPU, held by this closure
        if not arguments:
            raise RuntimeError("the units before the encoder produced nothing")
        return arguments, references

    @staticmethod
    def _embed(pipe, arguments: dict[str, Any]) -> dict[str, Any]:
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PromptEmbedder

        captured = MiniMaxH3Unit_PromptEmbedder().process(pipe, **arguments)
        if not captured:
            raise RuntimeError("the encoder produced no embedding")
        return {k: v.detach().cpu() for k, v in captured.items()}

    # --- stage 2: denoise + decode --------------------------------------------------------------------------------

    def _denoise(self, job: Job, inputs: dict[str, Any], embeddings: dict[str, Any],
                 references: dict[str, Any], turbo: Path | None, native: bool):
        import torch

        plan = job.plan
        dit_file = H3_DIT_REF2VA if plan.uses_ref2va else H3_DIT_FL2VA
        dit_plan = None
        if not native and self._placement != "mono":
            dit_plan = choisir_placement(
                relever_cartes(), diffusion=self._files[dit_file].stat().st_size,
                video=self._files[H3_VIDEO_VAE].stat().st_size, audio=self._files[H3_AUDIO_VAE].stat().st_size,
                mode=self._placement, gpu=None, marge_vram=VRAM_MARGIN)
        self._used_split = dit_plan is not None
        principal = dit_plan.principal if dit_plan else torch.cuda.current_device()
        torch.cuda.set_device(principal)
        devices = (principal, dit_plan.secondaire) if dit_plan else (principal,)
        job.metrics["placement"] = ({"mode": dit_plan.mode, "gpus": list(devices)} if dit_plan
                                    else {"mode": "native", "gpus": [principal]})
        components = [("dit", dit_file, DIT_MARGIN), *self._vaes()]
        with peak_memory(job, devices):
            pipe = state = None
            try:
                job.enter("denoise", plan.steps)
                pipe = self._pipeline(job, "denoise", components, dit_plan=dit_plan)
                split = getattr(pipe, "_split_state", None)
                load_device = "cpu" if split is not None else None
                if turbo is not None:
                    self._apply_lora(pipe, turbo, 1.0, load_device=load_device)
                for lora in plan.loras:
                    self._apply_lora(pipe, lora.path, lora.weight, load_device=load_device)
                if split is not None:
                    split.placer_loras()
                state = self._install_conditioning(pipe, embeddings, references)
                job.check()
                steps = job.steps(plan.steps, on_last=lambda: job.enter("decode"))
                video, audio = pipe(**inputs, progress_bar_cmd=steps)
                job.leave()
                rate = pipe.audio_vae.sample_rate
                audio = to_cpu(audio)
            except BaseException:
                job.abort()
                raise
            finally:
                if pipe is not None and getattr(pipe, "_split_state", None) is not None:
                    pipe._split_state.fermer()
                if state is not None:
                    state.clear()
                pipe = state = split = None  # noqa: F841
                release_gpu()
        return video, audio, rate

    @staticmethod
    def _install_conditioning(pipe, embeddings: dict[str, Any], references: dict[str, Any]) -> dict:
        """Reuse prompt and reference outputs before running the DiT."""
        from diffsynth.pipelines.minimax_h3_audio_video import (
            MiniMaxH3Unit_PromptEmbedder, MiniMaxH3Unit_ReferenceEncoder,
        )

        state = {"embeddings": embeddings, "references": references}

        class _PrecomputedPrompt(MiniMaxH3Unit_PromptEmbedder):
            def process(self, pipe, prompt, **_ignored):  # noqa: ARG002
                return deplacer(state["embeddings"], pipe.device)

        class _PrecomputedReferences(MiniMaxH3Unit_ReferenceEncoder):
            def process(self, pipe, **_ignored):
                return deplacer(state["references"], pipe.device)

        for i, unit in enumerate(pipe.units):
            if isinstance(unit, MiniMaxH3Unit_PromptEmbedder):
                pipe.units[i] = _PrecomputedPrompt()
            elif isinstance(unit, MiniMaxH3Unit_ReferenceEncoder):
                pipe.units[i] = _PrecomputedReferences()
        return state

    @staticmethod
    def _apply_lora(pipe, path: Path, weight: float, *, load_device: str | None) -> None:
        apply_lora(pipe, path, weight, normalize=normaliser_etat_lora, alpha_of=alpha_metadonnees,
                   label="H3 DiT", load_device=load_device)

    # --- stage 3: mux ---------------------------------------------------------------------------------------------

    def _mux(self, job: Job, video, audio, rate: int) -> None:
        from diffsynth.utils.data.audio_video import write_video_audio

        plan = job.plan
        out = plan.output_path
        temp = out.with_name(f".{out.name}.part.mp4")
        try:
            write_video_audio(video, audio, str(temp), fps=FPS, audio_sample_rate=rate)
            if plan.continue_from is None:
                os.replace(temp, out)
                return
            joint = finish.finish_continuation(
                temp, out.with_name(f".{out.name}.cut.mp4"), previous=plan.continue_from,
                previous_frames=probe_previous(plan.continue_from), overlap=plan.overlap,
                output_frames=plan.output_frames, family="h3")
            os.replace(out.with_name(f".{out.name}.cut.mp4"), out)
            job.metrics.update(joint)
        finally:
            temp.unlink(missing_ok=True)
            out.with_name(f".{out.name}.cut.mp4").unlink(missing_ok=True)


def _oom():
    import torch

    return torch.OutOfMemoryError
