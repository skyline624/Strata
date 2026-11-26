"""Keep one Qwen checkpoint on GPU and park previously used modes on CPU."""

import gc
import logging
import os
import threading
import time
import traceback
from pathlib import Path
from collections.abc import Callable
from contextlib import closing
from typing import Any

from qwen_tts_worker.domain import GenerateCommand, Mode, WorkerModelError

logger = logging.getLogger(__name__)


def _release_exception_frames(exc: BaseException) -> None:
    """Drop failed backend frames before collecting tensors and CUDA graphs."""
    pending = [exc]
    visited = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend(e for e in (current.__cause__, current.__context__) if e is not None)


class QwenModelManager:
    def __init__(
        self,
        model_ids: dict[Mode, str],
        loader: Callable[[Mode, str], Any],
        cuda_cleanup: Callable[[], None],
        idle_s: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._model_ids = model_ids
        self._loader = loader
        self._cuda_cleanup = cuda_cleanup
        self._idle_s = idle_s
        self._clock = clock
        self._lock = threading.RLock()
        self._model = None
        self._mode: Mode | None = None
        self._parked: dict[Mode, Any] = {}
        self._state = "idle"
        self._last_used: float | None = None
        self._last_error: str | None = None

    def generate(self, command: GenerateCommand):
        with self._lock:
            load_started = self._clock()
            self._ensure_loaded(command.mode)
            load_ms = max(0.0, (self._clock() - load_started) * 1000)
            self._state = "generating"
            started = self._clock()
            try:
                waveform, sample_rate = self._model.generate(command)
            except Exception as exc:
                logger.exception("Qwen generation failed (mode=%s)", command.mode.value)
                _release_exception_frames(exc)
                code = "cuda_oom" if "out of memory" in str(exc).lower() else "generation_failed"
                self._last_error = code
                self._unload_locked(final_state="error")
                raise WorkerModelError(code, "La génération Qwen a échoué.") from exc
            inference_ms = max(0.0, (self._clock() - started) * 1000)
            self._state = "ready"
            self._last_used = self._clock()
            return waveform, sample_rate, load_ms, inference_ms

    def load(self, mode: Mode) -> None:
        with self._lock:
            self._ensure_loaded(mode)

    def stream(self, command: GenerateCommand):
        """Produit les morceaux sur le meme thread et garde le modele reserve."""
        with self._lock:
            self._ensure_loaded(command.mode)
            self._state = "generating"
            try:
                with closing(self._model.stream(command)) as chunks:
                    yield from chunks
            except Exception as exc:
                logger.exception("Qwen streaming failed (mode=%s)", command.mode.value)
                _release_exception_frames(exc)
                code = "cuda_oom" if "out of memory" in str(exc).lower() else "generation_failed"
                self._last_error = code
                self._unload_locked(final_state="error")
                raise WorkerModelError(code, "La generation Qwen a echoue.") from exc
            finally:
                if self._model is not None:
                    self._state = "ready"
                    self._last_used = self._clock()

    def suspend(self) -> None:
        with self._lock:
            self._park_locked()

    def _park_locked(self) -> None:
        if self._model is None or self._mode is None:
            return
        if not callable(getattr(self._model, "suspend", None)):
            self._unload_locked(final_state="idle")
            return
        self._model.suspend()
        logger.info("Qwen TTS mode %s parked in RAM", self._mode.value)
        self._parked[self._mode] = self._model
        self._model = None
        self._mode = None
        self._last_used = None
        self._cuda_cleanup()
        self._state = "sleeping"

    def unload(self) -> None:
        with self._lock:
            self._parked.clear()
            self._unload_locked(final_state="idle")

    def unload_if_idle(self) -> bool:
        """Decharge apres inactivite ; idle_s <= 0 desactive le dechargement."""
        with self._lock:
            if self._idle_s <= 0:
                return False
            if self._model is None or self._last_used is None:
                return False
            if self._clock() - self._last_used < self._idle_s:
                return False
            self._unload_locked(final_state="idle")
            return True

    def health(self) -> dict:
        # Ce snapshot ne doit jamais attendre le verrou d'une inference longue.
        return {
            "state": self._state,
            "loaded_model": self._model_ids.get(self._mode) if self._mode else None,
            "last_error": self._last_error,
        }

    def _ensure_loaded(self, mode: Mode) -> None:
        if self._model is not None and self._mode is mode:
            return
        self._state = "loading"
        try:
            self._park_locked()
            if model := self._parked.pop(mode, None):
                model.resume()
                self._model = model
                logger.info("Qwen TTS mode %s resumed from RAM", mode.value)
            else:
                self._model = self._loader(mode, self._model_ids[mode])
            self._mode = mode
            self._state = "ready"
            self._last_error = None
        except Exception as exc:
            logger.exception("Qwen loading failed (mode=%s)", mode.value)
            _release_exception_frames(exc)
            self._last_error = "model_load_failed"
            self._unload_locked(final_state="error")
            raise WorkerModelError("model_load_failed", "Le modèle Qwen n'a pas pu être chargé.") from exc

    def _unload_locked(self, final_state: str) -> None:
        had_model = self._model is not None
        if had_model:
            self._state = "unloading"
        self._model = None
        self._mode = None
        self._last_used = None
        # A loader can allocate GPU tensors before assigning self._model.
        gc.collect()
        self._cuda_cleanup()
        self._state = final_state


class QwenModelAdapter:
    def __init__(self, model, mode: Mode, *, backend: str = "standard", chunk_size: int = 8,
                 sampling: dict | None = None, seed: int | None = None):
        self._model = model
        self._base = None
        self._mode = mode
        self._backend = backend
        self._chunk_size = chunk_size
        self._seed = seed
        self._sampling = dict(sampling or {})
        if backend != "cuda_graphs":
            # qwen_tts expose le sous-talker a part ; faster_qwen3_tts le derive des parametres principaux.
            self._sampling.update({f"subtalker_{key}": value for key, value in self._sampling.items()})

    def suspend(self) -> None:
        import torch

        torch.cuda.synchronize()
        self._base = self._model.model if self._backend == "cuda_graphs" else self._model
        self._model = None  # captured graphs, KV buffers and reference prompts may hold CUDA tensors
        self._move_weights("cpu")

    def resume(self) -> None:
        import torch

        device = "cuda:0"
        self._move_weights(device)
        if self._backend != "cuda_graphs":
            self._model = self._base
            return

        from faster_qwen3_tts import FasterQwen3TTS
        from faster_qwen3_tts.predictor_graph import PredictorGraph
        from faster_qwen3_tts.talker_graph import TalkerGraph

        model = self._base.model
        talker = model.talker
        config = model.config.talker_config
        predictor = talker.code_predictor
        dtype = torch.bfloat16
        self._model = FasterQwen3TTS(
            base_model=self._base,
            predictor_graph=PredictorGraph(predictor, predictor.model.config, config.hidden_size,
                                           device=device, dtype=dtype, do_sample=True, top_k=50, temperature=0.9),
            talker_graph=TalkerGraph(talker.model, config, device=device, dtype=dtype, max_seq_len=2048),
            device=device, dtype=dtype, max_seq_len=2048,
        )

    def _move_weights(self, target: str) -> None:
        import torch

        device = torch.device(target)
        self._base.model.to(device)
        self._base.device = device
        tokenizer = getattr(self._base.model, "speech_tokenizer", None)
        if tokenizer is not None:
            tokenizer.model.to(device)
            tokenizer.device = device

    def _reseed(self) -> None:
        """Meme graine avant chaque partie : l'intonation ne derive pas d'une partie a l'autre."""
        if self._seed is not None:
            import torch
            torch.manual_seed(self._seed)  # seme aussi tous les CUDA

    def _arguments(self, command: GenerateCommand):
        options = {"text": command.text, "language": command.language, **self._sampling}
        if self._mode is Mode.CUSTOM:
            return "generate_custom_voice", {**options, "speaker": command.speaker, "instruct": command.instruct}
        elif self._mode is Mode.DESIGN:
            return "generate_voice_design", {**options, "instruct": command.instruct}
        clone_flag = "xvec_only" if self._backend == "cuda_graphs" else "x_vector_only_mode"
        return "generate_voice_clone", {
            **options, "ref_audio": command.reference_audio, "ref_text": command.reference_text,
            clone_flag: False,
        }

    def generate(self, command: GenerateCommand):
        method, options = self._arguments(command)
        self._reseed()
        wavs, rate = getattr(self._model, method)(**options)
        return wavs[0], rate

    def stream(self, command: GenerateCommand):
        """Rend l'audio au fil de la generation, sans attendre la phrase entiere."""
        if self._backend != "cuda_graphs":
            raise WorkerModelError("streaming_unavailable", "Le streaming exige CUDA Graphs.")
        method, options = self._arguments(command)
        self._reseed()
        with closing(getattr(self._model, method + "_streaming")(
            **options, chunk_size=self._chunk_size,
        )) as chunks:
            for waveform, rate, _timing in chunks:
                yield waveform, rate


def load_qwen_model(mode: Mode, model_id: str) -> QwenModelAdapter:
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    threads = int(os.environ.get("TTS_CPU_THREADS", "1"))
    chunk_size = int(os.environ.get("TTS_STREAM_CHUNK_SIZE", "8"))
    if threads < 1 or not 1 <= chunk_size <= 32:
        raise ValueError("TTS_CPU_THREADS >= 1 et TTS_STREAM_CHUNK_SIZE entre 1 et 32 requis.")
    torch.set_num_threads(threads)
    if Path(model_id).is_dir():
        model_path = model_id
    else:
        try:
            model_path = snapshot_download(model_id, local_files_only=True)
        except LocalEntryNotFoundError:
            model_path = snapshot_download(model_id)
    backend = os.environ.get("TTS_BACKEND", "cuda_graphs")
    if backend == "cuda_graphs":
        from faster_qwen3_tts import FasterQwen3TTS
        model = FasterQwen3TTS.from_pretrained(
            model_path, device="cuda:0", dtype=torch.bfloat16,
            attn_implementation="sdpa", max_seq_len=2048,
        )
    elif backend == "standard":
        from qwen_tts import Qwen3TTSModel
        model = Qwen3TTSModel.from_pretrained(
            model_path, device_map="cuda:0", dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    else:
        raise ValueError("TTS_BACKEND doit etre cuda_graphs ou standard.")
    # Echantillonnage plus calme que les defauts (0.9 / 50) et reproductible : narration stable.
    sampling = {"temperature": float(os.environ.get("TTS_TEMPERATURE", "0.7")),
                "top_k": int(os.environ.get("TTS_TOP_K", "30"))}
    seed = int(os.environ.get("TTS_SEED", "1234"))
    return QwenModelAdapter(model, mode, backend=backend, chunk_size=chunk_size, sampling=sampling, seed=seed)


def cuda_cleanup() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def cuda_memory_allocated_mib() -> float:
    """Retourne la VRAM active vue par le processus worker Qwen."""
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 2**20
