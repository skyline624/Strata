"""Contract between the gRPC layer and an engine, plus the start-up steps both engines run."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from serveur_ia_engine.proto.video.v1 import video_pb2

from serveur_ia_diffsynth.jobs import Job

from . import media

log = logging.getLogger("serveur_ia_video")

ALL_MODES = (
    video_pb2.VIDEO_MODE_TEXT, video_pb2.VIDEO_MODE_FRAMES, video_pb2.VIDEO_MODE_REFERENCES,
    video_pb2.VIDEO_MODE_CONTINUATION,
)


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    width: int
    height: int
    frames: int
    fps: int
    seed: int
    metrics: dict[str, Any] = field(default_factory=dict)


class VideoEngine(Protocol):
    family: str
    model_ids: tuple[str, ...]

    def load(self) -> None:
        """Verify the weights, import the stack, install the patches, warm the caches. Raises on a broken install."""

    def models(self) -> list[video_pb2.VideoModelInfo]: ...

    def generate(self, job: Job) -> GenerationOutput:
        """Write `job.plan.output_path`; report through `job`; raise `Cancelled` when asked to stop."""

    def loaded_models(self) -> list[tuple[str, int]]:
        """(model id, VRAM bytes) for Describe / Health."""


def probe_previous(path: Path) -> int:
    """Frame count of the previous sequence of a continuation."""
    info = media.probe(path)
    if info.frames is None:
        raise ValueError(f"{path} has no video stream")
    return info.frames
