"""Start-up steps every DiffSynth engine runs: patches, weight checks, CUDA check, page-cache warm-up."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .jobs import GIB
from .models import ModelFile, ModelPaths

log = logging.getLogger("serveur_ia_diffsynth")


def install_patches() -> None:
    """DiffSynth patches the vendored code relies on, installed once for the process (they were per-stage processes)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .native import chargement_direct, lora_en_place, prechargement

    lora_en_place.installer()
    chargement_direct.installer()
    prechargement.installer()


def check_weights(paths: ModelPaths, files: tuple[ModelFile, ...]) -> dict[ModelFile, Path]:
    """Every file is present with the pinned size, and every safetensors header parses (a truncated copy fails here)."""
    from .native import chargement_direct

    resolved = {f: paths.resolve(f) for f in files}
    for file, path in resolved.items():
        if path.suffix == ".safetensors":
            chargement_direct.entete(str(path))
        log.info("weights ok: %s (%.2f GiB)", file.path, path.stat().st_size / GIB)
    return resolved


def warm_page_cache(paths: list[Path], budget_bytes: int) -> int:
    """Read `paths` (in priority order) once so the next mount hits the page cache; stops at `budget_bytes`.

    The weights are mounted from disk at the start of each stage (they do not all fit in VRAM together), so a warm
    cache is what makes a stage start in seconds instead of minutes. Returns the bytes read."""
    done = 0
    for path in paths:
        size = path.stat().st_size
        if done + size > budget_bytes:
            continue
        with path.open("rb", buffering=0) as stream:
            while stream.read(64 * 1024 * 1024):
                pass
        done += size
    return done


def warm_budget_bytes() -> int:
    return int(float(os.environ.get("SERVEURIA_WARM_GIB", "24")) * GIB)


def require_cuda(min_devices: int) -> int:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to this engine (CUDA_VISIBLE_DEVICES empty or driver missing)")
    count = torch.cuda.device_count()
    if count < min_devices:
        log.warning("%d CUDA device(s) visible, %d expected: the single-card path will be used", count, min_devices)
    return count
