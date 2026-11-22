"""LTX-2.5 distilled engine: encode, denoise (two passes), decode, mux (port of studio-sequences `ltx_diffsynth.py`).

One call is three GPU stages, each building its own pipeline and giving its memory back before the next:

1. encode: Gemma (int8) reads the prompt, then the connectors turn its hidden states into video / audio contexts.
2. denoise: the DiT does 8 distilled steps at half resolution, the latents are upsampled x2, then 3 refine steps; the
   pipeline is stopped there and the latents kept. With two cards the 48 DiT blocks are split between them
   (RepartitionLTX); with one the DiT is streamed from the page cache.
3. decode: the video VAE decodes in tiles (shared between the two cards when there are two), the audio VAE and
   vocoder decode the sound.
4. mux: write the MP4; a continuation is cut at the joint (finish.py).
"""

from __future__ import annotations

import copy
import logging
import os
import time
from pathlib import Path
from typing import Any

from serveur_ia_engine.proto.video.v1 import video_pb2

from . import finish, media
from .catalog import (
    LTX_AUDIO_VAE, LTX_DIT, LTX_FILES, LTX_MODEL, LTX_POST_MODULES, LTX_TEXT_ENCODER, LTX_TOKENIZER,
    LTX_TOKENIZER_CONFIG, LTX_UPSAMPLER, LTX_VIDEO_VAE,
)
from .engine_base import GenerationOutput, probe_previous
from serveur_ia_diffsynth.jobs import GIB, Job, peak_memory, placement_config, release_gpu, to_cpu, vram_limit_gib
from serveur_ia_diffsynth.lora import apply_lora
from serveur_ia_diffsynth.models import ModelFile, ModelPaths
from serveur_ia_diffsynth.native.h3_multi_gpu import RepartitionIndisponible, relever_cartes
from serveur_ia_diffsynth.native.ltx_multi_gpu import (
    MODES_LTX, DecodageReparti, RepartitionLTX, choisir_placement_decodage, choisir_placement_ltx,
)
from serveur_ia_diffsynth.runtime import check_weights, install_patches, require_cuda, warm_budget_bytes, warm_page_cache
from .plan import FPS, LTX_GRID, LTX_REFINE_STEPS, LTX_STEPS, GenerationPlan

log = logging.getLogger("serveur_ia_video")

VRAM_MARGIN = int(1.5 * GIB)
TOTAL_STEPS = LTX_STEPS + LTX_REFINE_STEPS
# Components kept by DiffSynth's converters after it splits the Comfy files:
# name -> (file, DiffSynth model-pool name, weight bytes of the component, working memory while it computes).
COMPONENTS: dict[str, tuple[ModelFile, str, int, int]] = {
    "text_encoder": (LTX_TEXT_ENCODER, "ltx2_text_encoder", 13_028_498_592, 4 * GIB),
    "text_encoder_post_modules": (LTX_POST_MODULES, "ltx2_text_encoder_post_modules", 6_344_455_168, 4 * GIB),
    "dit": (LTX_DIT, "ltx2_dit", 19_483_190_960, 6 * GIB),
    "video_vae_encoder": (LTX_VIDEO_VAE, "ltx2_video_vae_encoder", 637_874_306, 3 * GIB),
    "upsampler": (LTX_UPSAMPLER, "ltx2_latent_upsampler", 995_778_752, 3 * GIB),
    "video_vae_decoder": (LTX_VIDEO_VAE, "ltx25_diffusion_video_vae_decoder", 834_268_000, 6 * GIB),
    "audio_vae_decoder": (LTX_AUDIO_VAE, "ltx2_audio_vae_decoder", 63_830_788, 2 * GIB),
    "audio_vocoder": (LTX_AUDIO_VAE, "ltx2_audio_vocoder", 258_170_064, 2 * GIB),
    # A continuation whose previous sequence has sound: the sound kept outside the regenerated part is encoded.
    "audio_vae_encoder": (LTX_AUDIO_VAE, "ltx2_audio_vae_encoder", 42_666_528, 2 * GIB),
}
DIT_ANNEXES = ("video_vae_encoder", "upsampler", "audio_vae_encoder")


class _DenoiseDone(Exception):
    """Stops the native pipeline before its decoders, which run in stage 3."""


def _share_disk_maps(disk_map, memo):
    # The non-recursive Gemma blocks hold quantized children, hence their DiskMap. DiffSynth copies them for the
    # temporary computation: safe_open readers cannot be copied and stay shared.
    memo[id(disk_map)] = disk_map
    return disk_map


def _copy_quantized_layer(layer, memo):
    # The wrapper's __getattr__ delegates __deepcopy__ to its Comfy Linear: the copy would become a plain Linear on
    # meta, without reading the weights. Keep the wrapper and its loading state.
    clone = object.__new__(type(layer))
    memo[id(layer)] = clone
    clone.__setstate__(copy.deepcopy(layer.__getstate__(), memo))
    return clone


def continuation_args(plan: GenerationPlan, previous: Path, previous_frames: int) -> dict[str, Any]:
    """DiffSynth "retake" arguments of a continuation: the last `overlap` frames of the previous sequence (and their
    sound) open the render, its last frame is held and silence completes it, and only the part after the overlap is
    regenerated. Measured on studio-sequences (22/10): joint jump 1.5x the gap between neighbouring frames, against
    1.9x with a start image, and the sound goes on."""
    import numpy as np
    import torch
    from PIL import Image

    overlap, rendered = plan.overlap, plan.rendered_frames
    frames = media.read_numbered_frames(previous, list(range(previous_frames - overlap, previous_frames)))
    size = (plan.width, plan.height)
    frames = [f.convert("RGB") if f.size == size else f.convert("RGB").resize(size, Image.LANCZOS) for f in frames]
    frames += [frames[-1]] * (rendered - len(frames))
    overlap_s, duration = overlap / FPS, rendered / FPS
    # DiffSynth redoes every latent block whose end is >= the region start: start half a frame after the limit, or the
    # last reused block (frames 17 to 24) is redone and the joint jumps.
    regions = [((overlap + 0.5) / FPS, duration)]
    args: dict[str, Any] = {"retake_video": frames, "retake_video_regions": regions}
    if media.probe(previous).has_audio:
        samples, rate = media.read_audio(previous, (previous_frames - overlap) / FPS, overlap_s)
        wanted = round(duration * rate)
        samples = np.pad(samples[:, :wanted], ((0, 0), (0, max(0, wanted - samples.shape[1]))))
        args |= {"retake_audio": torch.from_numpy(np.ascontiguousarray(samples)), "audio_sample_rate": rate,
                 "retake_audio_regions": regions}
    return args


class LtxEngine:
    family = "ltx"
    model_ids = (LTX_MODEL,)

    def __init__(self, paths: ModelPaths, placement: str | None = None) -> None:
        self._paths = paths
        self._placement = placement or os.environ.get("SERVEURIA_VIDEO_PLACEMENT", "auto")
        if self._placement not in MODES_LTX:
            raise ValueError(f"SERVEURIA_VIDEO_PLACEMENT must be one of {MODES_LTX} for LTX, got {self._placement!r}")
        self._files: dict[ModelFile, Path] = {}
        self._tokenizer_dir: Path | None = None
        self._used_split = False

    # --- lifecycle -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        media.require_ffmpeg()
        self._files = check_weights(self._paths, LTX_FILES)
        require_cuda(2 if self._placement == "reparti" else 1)
        install_patches()
        self._tokenizer_dir = self._paths.resolve_dir((LTX_TOKENIZER, LTX_TOKENIZER_CONFIG))
        order = [LTX_DIT, LTX_TEXT_ENCODER, LTX_POST_MODULES, LTX_VIDEO_VAE, LTX_UPSAMPLER, LTX_AUDIO_VAE]
        read = warm_page_cache([self._files[f] for f in order], warm_budget_bytes())
        log.info("page cache warmed with %.1f GiB", read / GIB)

    def loaded_models(self) -> list[tuple[str, int]]:
        return [(LTX_MODEL, 0)]

    def models(self) -> list[video_pb2.VideoModelInfo]:
        modes = [video_pb2.VIDEO_MODE_TEXT, video_pb2.VIDEO_MODE_FRAMES, video_pb2.VIDEO_MODE_CONTINUATION]
        return [video_pb2.VideoModelInfo(id=LTX_MODEL, modes=modes, frame_grid=LTX_GRID.label, default_fps=FPS,
                                          turbo=False, loras=True)]

    # --- call ----------------------------------------------------------------------------------------------------

    def generate(self, job: Job) -> GenerationOutput:
        plan = job.plan
        job.metrics.update(engine="ltx", placement_mode=self._placement, steps=LTX_STEPS, refine_steps=LTX_REFINE_STEPS,
                           rendered_frames=plan.rendered_frames, overlap=plan.overlap, loras=len(plan.loras))
        previous_frames = probe_previous(plan.continue_from) if plan.continue_from else 0
        retake = continuation_args(plan, plan.continue_from, previous_frames) if plan.continue_from else {}
        contexts = self._staged(job, "encode", lambda native: self._encode(job))
        latents = self._staged(job, "denoise", lambda native: self._denoise(job, contexts, retake, native))
        del contexts, retake
        video, audio, rate = self._staged(job, "decode", lambda native: self._decode(job, latents, native))
        del latents
        with job.stage("mux"):
            self._mux(job, video, audio, rate, previous_frames)
        return GenerationOutput(plan.width, plan.height, plan.output_frames, FPS, plan.seed, job.metrics)

    def _staged(self, job: Job, name: str, run):
        """Run a stage, allowing a one-card retry only in auto placement."""
        import torch

        self._used_split = False
        try:
            return run(self._placement == "mono")
        except (torch.OutOfMemoryError, RepartitionIndisponible) as error:
            failure = error
        if self._placement != "auto" or not self._used_split:
            raise failure
        log.warning("%s: split placement failed (%s); retrying on one card", name, type(failure).__name__)
        job.metrics.setdefault("fallbacks", []).append({"stage": name, "reason": f"{type(failure).__name__}: {failure}"})
        failure = None
        release_gpu()
        return run(True)

    # --- pipeline ------------------------------------------------------------------------------------------------

    def _pipeline(self, job: Job, stage: str, names: list[str], *, resident_plan=None, decode_plan=None):
        """A pipeline holding only the components `names`. `resident_plan`: the DiT and its annexes are mounted by
        RepartitionLTX afterwards, so DiffSynth only registers them."""
        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.core.vram.disk_map import DiskMap
        from diffsynth.core.vram.layers import AutoWrappedQuantizedModule
        from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline

        DiskMap.__deepcopy__ = _share_disk_maps
        AutoWrappedQuantizedModule.__deepcopy__ = _copy_quantized_layer
        free = torch.cuda.mem_get_info()[0]
        plan = resident_plan if resident_plan is not None else decode_plan
        # An explicit index: a bare 'cuda' is resolved to GPU 0 by safetensors.
        device = f"cuda:{plan.principal}" if plan is not None else f"cuda:{torch.cuda.current_device()}"
        pipe = LTX2AudioVideoPipeline(device=device, torch_dtype=torch.bfloat16)
        pipe.is_ltx25 = True
        started = time.monotonic()
        for name in names:
            file, pool_name, size, margin = COMPONENTS[name]
            if resident_plan is not None:
                config, limit = placement_config(False, device), 0
            else:
                limit = vram_limit_gib(size, margin, free, margin_bytes=VRAM_MARGIN)
                config = placement_config(limit is None, device)
            pool = pipe.download_and_load_models([ModelConfig(path=str(self._files[file]), **config)], vram_limit=limit)
            model = pool.fetch_model(pool_name)
            if model is None:
                raise RuntimeError(f"DiffSynth did not recognise the LTX component {pool_name}")
            setattr(pipe, name, model)
            del pool
        if resident_plan is not None:
            pipe._split_state = RepartitionLTX(pipe, resident_plan)
            job.metrics["placement"] = {"mode": "reparti", "gpus": [resident_plan.principal, resident_plan.secondaire]}
        job.metrics.setdefault("load_s", {})[stage] = round(time.monotonic() - started, 1)
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @staticmethod
    def _close(pipe) -> None:
        split = getattr(pipe, "_split_state", None)
        if split is not None:
            split.fermer()

    # --- stage 1: encode -----------------------------------------------------------------------------------------

    def _encode(self, job: Job) -> dict[str, Any]:
        import torch
        from diffsynth.models.ltx25_text_encoder import LTX25GemmaTokenizer
        from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoUnit_PromptEmbedder

        with job.stage("encode"), torch.no_grad(), peak_memory(job, (torch.cuda.current_device(),)):
            pipe = None
            try:
                pipe = self._pipeline(job, "encode", ["text_encoder", "text_encoder_post_modules"])
                pipe.tokenizer = LTX25GemmaTokenizer(self._tokenizer_dir)
                # The standard pipeline mounts Gemma and its connectors together. Splitting them keeps RAM and VRAM
                # bounded without changing the result: only the hidden states move on.
                pipe.load_models_to_device(["text_encoder"])
                hidden, mask = LTX2AudioVideoUnit_PromptEmbedder()._preprocess_text(pipe, job.plan.prompt)
                job.check()
                pipe.load_models_to_device(["text_encoder_post_modules"])
                video, audio, _ = pipe.text_encoder_post_modules.process_hidden_states(hidden, mask, "left")
                contexts = {"video_context": video.detach().cpu(), "audio_context": audio.detach().cpu()}
            finally:
                pipe = hidden = mask = video = audio = None  # noqa: F841
                release_gpu()
        return contexts

    # --- stage 2: denoise ----------------------------------------------------------------------------------------

    def _denoise(self, job: Job, contexts: dict[str, Any], retake: dict[str, Any], native: bool) -> dict[str, Any]:
        import torch
        from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoUnit_PromptEmbedder
        from PIL import Image

        plan = job.plan
        names = ["dit", "video_vae_encoder", "upsampler"] + (["audio_vae_encoder"] if "retake_audio" in retake else [])
        split = None
        if not native and self._placement != "mono":
            split = choisir_placement_ltx(
                relever_cartes(), diffusion=COMPONENTS["dit"][2], annexes=sum(COMPONENTS[n][2] for n in names[1:]),
                mode=self._placement, gpu=None, marge_vram=VRAM_MARGIN)
        self._used_split = split is not None
        principal = split.principal if split else torch.cuda.current_device()
        torch.cuda.set_device(principal)
        devices = (principal, split.secondaire) if split else (principal,)
        job.metrics["placement"] = ({"mode": "reparti", "gpus": list(devices)} if split
                                    else {"mode": "native", "gpus": [principal]})
        images, indices = [], []
        for path, index in ((plan.first_frame, 0), (plan.last_frame, plan.rendered_frames - 1)):
            if path is not None:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
                indices.append(index)
        state: dict[str, Any] = {"contexts": contexts, "latents": {}, "passes": 0}
        pipe = None
        with peak_memory(job, devices):
            try:
                job.enter("denoise", TOTAL_STEPS)
                pipe = self._pipeline(job, "denoise", names, resident_plan=split)
                self._apply_loras(pipe, plan)
                if (resident := getattr(pipe, "_split_state", None)) is not None:
                    resident.placer_loras()

                class _Precomputed(LTX2AudioVideoUnit_PromptEmbedder):
                    def process(self, pipe, prompt, **_ignored):  # noqa: ARG002
                        return {k: v.to(pipe.device) for k, v in state["contexts"].items()}

                pipe.units = [_Precomputed() if isinstance(u, LTX2AudioVideoUnit_PromptEmbedder) else u for u in pipe.units]
                # Keep the two passes and the conditioning of the pinned pipeline, then stop and keep the latents.
                denoise_stage = pipe.denoise_stage

                def capture(*args, **kwargs):
                    shared, positive, negative = denoise_stage(*args, **kwargs)
                    state["passes"] += 1
                    if state["passes"] == 2:
                        state["latents"].update({k: shared[k] for k in ("video_latents", "audio_latents")})
                        raise _DenoiseDone
                    return shared, positive, negative

                pipe.denoise_stage = capture
                job.check()
                try:
                    pipe(
                        prompt=plan.prompt, height=plan.height, width=plan.width, num_frames=plan.rendered_frames,
                        num_inference_steps=LTX_STEPS, seed=plan.seed, cfg_scale=1.0,
                        use_distilled_pipeline=True, use_two_stage_pipeline=True,
                        input_images=images or None, input_images_indexes=indices,
                        tiled=True, tile_size_in_pixels=256, tile_overlap_in_pixels=64,
                        progress_bar_cmd=job.steps(TOTAL_STEPS), **retake,
                    )
                except _DenoiseDone:
                    pass
                if not state["latents"]:
                    raise RuntimeError("the LTX pipeline produced no second-pass latents")
                latents = to_cpu(dict(state["latents"]))
                job.leave()
            except BaseException:
                job.abort()
                raise
            finally:
                if pipe is not None:
                    pipe.denoise_stage = None  # the bound method and closure hold the pipeline
                    self._close(pipe)
                state.clear()
                pipe = capture = denoise_stage = resident = None  # noqa: F841
                release_gpu()
        return latents

    @staticmethod
    def _apply_loras(pipe, plan: GenerationPlan) -> None:
        """Hot-load the request's LoRA onto the int8 DiT (on both cards when it is split)."""
        for lora in plan.loras:
            apply_lora(pipe, lora.path, lora.weight, label="LTX-2.5 DiT")

    # --- stage 3: decode -----------------------------------------------------------------------------------------

    def _decode(self, job: Job, latents: dict[str, Any], native: bool):
        import torch

        plan = job.plan
        tiles = None
        if not native and self._placement != "mono":
            tiles = choisir_placement_decodage(
                relever_cartes(), decodeur=COMPONENTS["video_vae_decoder"][2],
                marge_calcul=COMPONENTS["video_vae_decoder"][3], mode=self._placement, gpu=None, marge_vram=VRAM_MARGIN)
        self._used_split = tiles is not None
        principal = tiles.principal if tiles else torch.cuda.current_device()
        torch.cuda.set_device(principal)
        devices = (principal, tiles.secondaire) if tiles else (principal,)
        pipe = shared = None
        with job.stage("decode"), torch.no_grad(), peak_memory(job, devices):
            try:
                pipe = self._pipeline(job, "decode", ["video_vae_decoder", "audio_vae_decoder", "audio_vocoder"],
                                      decode_plan=tiles)
                pipe.load_models_to_device(["video_vae_decoder"])
                if tiles is not None:
                    shared = DecodageReparti(pipe.video_vae_decoder, [f"cuda:{d}" for d in devices])
                video = pipe.video_vae_decoder.decode(
                    latents["video_latents"].to(pipe.device, dtype=pipe.torch_dtype), tiled=True,
                    tile_size_in_pixels=256, tile_overlap_in_pixels=64, tile_size_in_frames=32,
                    tile_overlap_in_frames=8, seed=plan.seed, rand_device="cpu")
                if shared is not None:
                    shared.fermer()
                    job.metrics["decode_tiles"] = dict(zip(map(str, devices), shared.tuiles, strict=True))
                video = pipe.vae_output_to_video(video)
                job.check()
                pipe.load_models_to_device(["audio_vae_decoder", "audio_vocoder"])
                audio = pipe.audio_vae_decoder(latents["audio_latents"].to(pipe.device, dtype=pipe.torch_dtype))
                audio = to_cpu(pipe.output_audio_format_check(pipe.audio_vocoder(audio)))
                rate = pipe.audio_vocoder.output_sampling_rate
            finally:
                pipe = shared = None  # noqa: F841
                release_gpu()
        return video, audio, rate

    # --- stage 4: mux ---------------------------------------------------------------------------------------------

    def _mux(self, job: Job, video, audio, rate: int, previous_frames: int) -> None:
        from diffsynth.utils.data.audio_video import write_video_audio

        plan = job.plan
        out = plan.output_path
        temp = out.with_name(f".{out.name}.part.mp4")
        cut = out.with_name(f".{out.name}.cut.mp4")
        try:
            write_video_audio(video, audio, str(temp), fps=FPS, audio_sample_rate=rate)
            if plan.continue_from is None:
                os.replace(temp, out)
                return
            joint = finish.finish_continuation(
                temp, cut, previous=plan.continue_from, previous_frames=previous_frames, overlap=plan.overlap,
                output_frames=plan.output_frames, family="ltx")
            os.replace(cut, out)
            job.metrics.update(joint)
        finally:
            temp.unlink(missing_ok=True)
            cut.unlink(missing_ok=True)
