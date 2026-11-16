"""YuE2 engine: song generation and ABC score planning (port of studio-sequences `moteurs/yue2.py`).

Two calls, one process (the old project ran each step in a process of its own):

- score: the MoT (3B, BF16, 7.3 GB) writes only the ABC score (melody, chords), stage `abc`.
- song: the MoT writes the score (unless one is given or cot is off), then the semantic tokens of the song (`tokens`), then
  synthesises the acoustic latents (`synthesis`, flow matching, one chunk per context window); the VAE (FP32, 0.5 GB)
  decodes them to 48 kHz stereo (`decode`).

One model on the card at a time: the MoT computes the first three stages, then DiffSynth takes it down before the VAE goes
up (`_Pipeline.load_models_to_device`). The MoT is mounted whole on the card when it fits with its working memory (KV caches
of up to 24 576 positions, doubled by cfg), else streamed from the page cache (serveur_ia_diffsynth.jobs.vram_limit_gib).
Nothing is downloaded: the weights come from the model store, HF/DiffSynth stay offline.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from serveur_ia_diffsynth.jobs import GIB, Job, peak_memory, placement_config, release_gpu, vram_limit_gib
from serveur_ia_diffsynth.models import ModelPaths
from serveur_ia_diffsynth.runtime import check_weights, install_patches, require_cuda, warm_budget_bytes, warm_page_cache
from serveur_ia_engine.proto.music.v1 import music_pb2

from . import catalog
from .engine_base import ScoreOutput, SongOutput
from .plan import (
    ABC_MAX_TOKENS, FRAMES_PER_SECOND, SAMPLE_RATE, SEMANTIC_MAX_TOKENS, MusicPlan, check_context,
)
from .progress import Bars

log = logging.getLogger("serveur_ia_music")

# Working memory estimated on top of the weights while a model computes (old project): KV caches of the tokens (up to 24 576
# positions, doubled by cfg) and activations of the synthesis for the MoT, tiles of the decoder for the VAE.
MOT_WORK, VAE_WORK = 5 * GIB, 3 * GIB
VRAM_MARGIN = int(1.5 * GIB)
LANGUAGES = ("en", "zh")  # YuE2 only sings English and Chinese
MIN_SAMPLES = SAMPLE_RATE  # a song shorter than one second is a failed generation


# --- helpers without a GPU (tested) ---------------------------------------------------------------------------------


def token_budgets(config: dict[str, Any]) -> tuple[int, int]:
    """(abc, semantic) token budgets: yue2_generation_config.json, else DiffSynth's own defaults."""
    return (
        int(config.get("abc", {}).get("max_tokens", ABC_MAX_TOKENS)),
        int(config.get("semantic", {}).get("max_tokens", SEMANTIC_MAX_TOKENS)),
    )


def max_seconds(semantic_budget: int) -> int:
    return semantic_budget // FRAMES_PER_SECOND


def check_audio(audio: np.ndarray) -> None:
    """The decoded song is stereo, at least one second long and finite; RuntimeError otherwise (a bad seed, not a bad request)."""
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] < MIN_SAMPLES or not np.isfinite(audio).all():
        raise RuntimeError(
            f"YuE2 produced an invalid audio signal (shape {list(audio.shape)}: empty, not stereo or not finite): try another seed")


def write_wav(audio: np.ndarray, path: Path) -> None:
    """Atomic write of `audio` ([2, samples] float in [-1, 1]) as 16-bit PCM WAV at 48 kHz."""
    import soundfile

    temp = path.with_name(f".{path.name}.part")
    try:
        soundfile.write(temp, np.ascontiguousarray(audio.T), SAMPLE_RATE, subtype="PCM_16", format="WAV")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def reread_buffers(model) -> None:
    """DiffSynth rereads from disk only the parameters of a module (`required_params`). The position table of the MoT
    (`latent_pos_embed.pe`), a buffer without parameter that is in the file, was missing when it mounted ("Missing key(s) in
    state_dict: pe"), 22/10 in the old project. The buffers the file holds are added to the weights reread."""
    from diffsynth.core.vram.layers import AutoWrappedModule

    for module in model.modules():
        if not isinstance(module, AutoWrappedModule) or not module.disk_offload or module.disk_map is None:
            continue
        for name, _ in module.module.named_buffers():
            if name not in module.required_params and module.param_name(name) in module.disk_map:
                module.required_params.append(name)


# --- engine ---------------------------------------------------------------------------------------------------------


class Yue2Engine:
    family = "yue2"
    model_ids = (catalog.MODEL,)

    def __init__(self, paths: ModelPaths) -> None:
        self._paths = paths.in_store()  # both repositories ship model.safetensors: see catalog.py
        self._weights: dict[Any, Path] = {}
        self._config: dict[str, Any] = {}
        self._tokenizer: Any = None
        self._abc_budget, self._semantic_budget = ABC_MAX_TOKENS, SEMANTIC_MAX_TOKENS

    # --- lifecycle -----------------------------------------------------------------------------------------------

    def load(self) -> None:
        self._weights = check_weights(self._paths, catalog.WEIGHTS)
        tokenizer_file = self._paths.resolve(catalog.TOKENIZER)
        self._config = json.loads(self._paths.resolve(catalog.GENERATION_CONFIG).read_text(encoding="utf-8"))
        self._abc_budget, self._semantic_budget = token_budgets(self._config)
        require_cuda(1)
        install_patches()
        # Offline and without the Hub: a generation never downloads anything.
        for name, value in (("DIFFSYNTH_SKIP_DOWNLOAD", "True"), ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
            os.environ.setdefault(name, value)
        from diffsynth.models.yue2_tokenizer import YuE2TextTokenizer

        self._tokenizer = YuE2TextTokenizer(tokenizer_file)
        read = warm_page_cache([self._weights[catalog.MOT], self._weights[catalog.VAE]], warm_budget_bytes())
        log.info("page cache warmed with %.1f GiB", read / GIB)

    def loaded_models(self) -> list[tuple[str, int]]:
        return [(catalog.MODEL, 0)]

    def models(self) -> list[music_pb2.MusicModelInfo]:
        return [music_pb2.MusicModelInfo(
            id=catalog.MODEL, languages=list(LANGUAGES), max_seconds=max_seconds(self._semantic_budget))]

    # --- call ----------------------------------------------------------------------------------------------------

    def generate(self, job: Job) -> SongOutput | ScoreOutput:
        plan: MusicPlan = job.plan
        job.metrics.update(
            engine="yue2", cot=plan.cot, seed=plan.seed, score_only=plan.score_only, warnings=list(plan.warnings),
            style_chars=len(plan.style), lyrics_chars=len(plan.lyrics), abc_given=plan.abc is not None)
        if not plan.score_only:
            job.metrics.update(steps=plan.steps, cfg=plan.cfg)
        self._check_context(plan)
        return self._score(job) if plan.score_only else self._song(job)

    def _check_context(self, plan: MusicPlan) -> None:
        """Tokens of the request against the model context, before any model is loaded (ValueError = bad request)."""
        from diffsynth.pipelines.yue2 import YuE2Unit_ARGenerator as Generator

        abc_ids = self._tokenizer.encode(plan.abc) if plan.abc is not None else None
        prefix = Generator.prefix(plan.style, plan.lyrics, plan.cot, plan.abc, self._tokenizer, abc_ids)
        check_context(
            len(prefix), abc_budget=self._abc_budget, semantic_budget=self._semantic_budget,
            writes_abc=plan.cot != "off" and plan.abc is None, song=not plan.score_only, context=Generator.context)

    # --- pipeline ------------------------------------------------------------------------------------------------

    def _pipeline(self, job: Job, *, with_vae: bool):
        """The pipeline with the MoT placed for the free VRAM; the VAE (FP32) waits on the CPU and only goes up to decode."""
        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.pipelines.yue2 import YuE2Pipeline

        class _Pipeline(YuE2Pipeline):
            """One model on the card: the MoT comes down (DiffSynth) before the VAE goes up, and the other way round."""

            def load_models_to_device(self, model_names):
                super().load_models_to_device(model_names)
                if self.vae is not None:
                    target = self.device if "vae" in model_names else "cpu"
                    if self.vae.decoder_device != torch.device(target):
                        self.vae.to(target)
                        torch.cuda.empty_cache()

        index = torch.cuda.current_device()
        device = f"cuda:{index}"  # an explicit index: a bare 'cuda' is resolved to GPU 0 by safetensors
        free = torch.cuda.mem_get_info(index)[0]
        limit = vram_limit_gib(catalog.MOT.bytes, MOT_WORK, free, margin_bytes=VRAM_MARGIN)
        job.metrics["placement"] = {"device": index, "mode": "whole" if limit is None else "streamed", "free_gib": round(free / GIB, 2)}
        log.info("MoT on %s (%s, %.1f GiB free)", device, job.metrics["placement"]["mode"], free / GIB)

        started = time.monotonic()
        pipe = _Pipeline(device=device, torch_dtype=torch.bfloat16)
        mot_config = ModelConfig(path=str(self._weights[catalog.MOT]), **placement_config(limit is None, device))
        pipe.mot = pipe.download_and_load_models([mot_config], vram_limit=limit).fetch_model("yue2_mot")
        reread_buffers(pipe.mot)
        if with_vae:
            # The decoder stays FP32; loaded on the CPU, it goes up whole for the decode.
            vae_config = ModelConfig(
                path=str(self._weights[catalog.VAE]), computation_device="cpu", computation_dtype=torch.float32)
            pipe.vae = pipe.download_and_load_models([vae_config]).fetch_model("yue2_vae")
        pipe.tokenizer = self._tokenizer
        pipe.generation_config = self._config
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        job.metrics["load_s"] = round(time.monotonic() - started, 1)
        return pipe

    @staticmethod
    def _unmount(pipe) -> None:
        """Offload the models before the pipeline is dropped, also after a cancel or a failure: dropping a mounted model
        corrupted the CUDA context and left ~14 GiB taken (image engine, same DiffSynth)."""
        if pipe is None:
            return
        try:
            pipe.load_models_to_device([])
        except Exception:  # noqa: BLE001 - best effort, the original error is the one to report
            log.warning("could not offload the models", exc_info=True)

    @staticmethod
    def _devices() -> tuple[int, ...]:
        import torch

        return tuple(range(torch.cuda.device_count()))

    # --- score ---------------------------------------------------------------------------------------------------

    def _score(self, job: Job) -> ScoreOutput:
        plan: MusicPlan = job.plan
        pipe = None
        with peak_memory(job, self._devices()):
            try:
                pipe = self._pipeline(job, with_vae=False)
                job.check()
                abc = pipe.plan(prompt=plan.style, lyrics=plan.lyrics, cot=plan.cot, seed=plan.seed, progress_bar_cmd=Bars(job))
                job.leave()
            except BaseException:
                job.abort()
                raise
            finally:
                self._unmount(pipe)
                pipe = None  # noqa: F841
                release_gpu()
        if not (abc or "").strip():
            raise RuntimeError("YuE2 wrote no score: try another seed")
        return ScoreOutput(abc.strip(), plan.seed, job.metrics)

    # --- song ----------------------------------------------------------------------------------------------------

    def _song(self, job: Job) -> SongOutput:
        from diffsynth.pipelines.yue2 import YuE2Unit_ScorePlanner

        plan: MusicPlan = job.plan

        class _Planner(YuE2Unit_ScorePlanner):
            """Keeps the score actually used (planned here or given) to hand it back."""

            def __init__(self) -> None:
                super().__init__()
                self.abc: str | None = None

            def process(self, pipe, **inputs):
                result = super().process(pipe, **inputs)
                self.abc = result["abc_text"]
                return result

        pipe = audio = None
        planner = _Planner()
        with peak_memory(job, self._devices()):
            try:
                pipe = self._pipeline(job, with_vae=True)
                job.check()
                pipe.units = [planner if isinstance(unit, YuE2Unit_ScorePlanner) else unit for unit in pipe.units]
                audio = pipe(
                    prompt=plan.style, lyrics=plan.lyrics, cot=plan.cot, abc=plan.abc, cfg_scale=plan.cfg, seed=plan.seed,
                    num_inference_steps=plan.steps, progress_bar_cmd=Bars(job))
                job.leave()
            except BaseException:
                job.abort()
                raise
            finally:
                self._unmount(pipe)
                pipe = None  # noqa: F841
                release_gpu()
        samples = audio.numpy()
        del audio
        check_audio(samples)
        write_wav(samples, plan.output_path)
        duration = round(samples.shape[1] / SAMPLE_RATE, 2)
        job.metrics["duration_s"] = duration
        return SongOutput(str(plan.output_path), duration, plan.seed, (planner.abc or "").strip(), job.metrics)
