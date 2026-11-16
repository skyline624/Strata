"""Per-call plumbing every DiffSynth engine shares: `Job` (progress, cooperative cancel, metrics) and GPU helpers."""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("serveur_ia_diffsynth")
GIB = 1024**3

Report = Callable[[float, float, str], None]


class Cancelled(Exception):
    """The client cancelled the call; raised between denoising steps and between stages."""


@dataclass(slots=True)
class Job:
    """One `Generate` call as the engines see it: progress reports, cooperative cancel and metrics."""

    plan: Any  # the engine's own validated request (video / image: GenerationPlan)
    report: Report
    cancelled: Callable[[], bool] = lambda: False
    metrics: dict[str, Any] = field(default_factory=lambda: {"stages_s": {}})
    # Sends an extra event of the module's stream as is (image: one per finished image); progress goes through `report`.
    emit: Callable[[Any], None] = lambda event: None
    _stage: str | None = field(default=None, repr=False)
    _total: float = field(default=1, repr=False)
    _started: float = field(default=0.0, repr=False)

    def check(self) -> None:
        """Raise `Cancelled` if the client cancelled; called between steps and stages, never inside a kernel."""
        if self.cancelled():
            raise Cancelled

    def enter(self, name: str, total: float = 1) -> None:
        """Close the current stage (reported complete) and open `name`, reported as 0/total."""
        self.leave()
        self.check()
        self._stage, self._total, self._started = name, total, time.monotonic()
        self.report(0, total, name)

    def leave(self) -> None:
        if self._stage is not None:
            self._time()
            self.report(self._total, self._total, self._stage)
            self._stage = None

    def abort(self) -> None:
        """The current stage failed or was cancelled: time it, do not report it complete."""
        if self._stage is not None:
            self._time()
            self._stage = None

    def _time(self) -> None:
        stages = self.metrics["stages_s"]
        stages[self._stage] = round(stages.get(self._stage, 0.0) + time.monotonic() - self._started, 2)

    @contextmanager
    def stage(self, name: str, total: float = 1) -> Iterator[None]:
        self.enter(name, total)
        try:
            yield
        except BaseException:
            self.abort()
            raise
        self.leave()

    def steps(self, total: int, *, first: int = 0, on_last: Callable[[], None] | None = None):
        """A DiffSynth `progress_bar_cmd`: report every finished step of the current stage, then check for cancel.

        `first`: steps already done (LTX runs two passes with one counter). `on_last` runs once the loop is
        exhausted, before the pipeline goes on with its decode."""
        done = first
        stage = self._stage or "denoise"

        def wrap(iterable: Iterable) -> Iterator:
            nonlocal done
            for value in iterable:
                yield value
                done += 1
                self.report(done, total, stage)
                self.check()
            if on_last is not None and done >= total:
                on_last()

        return wrap


@contextmanager
def peak_memory(job: Job, devices: tuple[int, ...]) -> Iterator[None]:
    """Record the peak VRAM (GiB) of each device in `job.metrics["peak_vram_gib"]`."""
    import torch

    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        yield
    finally:
        peaks = job.metrics.setdefault("peak_vram_gib", {})
        for device in devices:
            peaks[str(device)] = max(peaks.get(str(device), 0.0), round(torch.cuda.max_memory_allocated(device) / GIB, 2))


def release_gpu(devices: tuple[int, ...] | None = None) -> None:
    """Return the memory of a finished stage: collect garbage, flush the CUDA caches of every visible card."""
    import torch

    gc.collect()
    if not torch.cuda.is_available():
        return
    for device in devices if devices is not None else range(torch.cuda.device_count()):
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()


def vram_in_use_gib() -> dict[str, float]:
    import torch

    return {str(i): round(torch.cuda.memory_allocated(i) / GIB, 2) for i in range(torch.cuda.device_count())}


def to_cpu(value):
    """Tensors (alone or in tuples, lists, dicts) moved to the CPU; anything else is returned as is."""
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, tuple | list):
        return type(value)(to_cpu(v) for v in value)
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    return value


def placement_config(whole_on_gpu: bool, device: str) -> dict[str, Any]:
    """DiffSynth `ModelConfig` placement: weights wait on disk (read through the page cache), and the model is mounted
    whole on `device` for its stage, or streamed layer group by layer group when it does not fit."""
    import torch

    bf16 = torch.bfloat16
    mount = {"onload_device": device, "onload_dtype": bf16} if whole_on_gpu else {"onload_device": "disk", "onload_dtype": "disk"}
    return {
        "offload_device": "disk", "offload_dtype": "disk", **mount,
        "preparing_device": device, "preparing_dtype": bf16,
        "computation_device": device, "computation_dtype": bf16,
    }


def vram_limit_gib(model_bytes: int, work_bytes: int, free_bytes: int, *, margin_bytes: int = int(1.5 * GIB),
                   min_compute_bytes: int = 3 * GIB) -> float | None:
    """None when `model_bytes` + working memory fit in the free VRAM (mount whole); else the VRAM limit (GiB) handed to
    DiffSynth, which then streams the model. Raises MemoryError when even streaming leaves too little to compute."""
    usable = free_bytes - margin_bytes
    if model_bytes + work_bytes <= usable:
        return None
    limit = usable - work_bytes
    if limit < min_compute_bytes:
        raise MemoryError(
            f"{usable / GIB:.1f} GiB of VRAM usable, at least {(min_compute_bytes + work_bytes) / GIB:.1f} needed to compute"
        )
    return round(limit / GIB, 2)
