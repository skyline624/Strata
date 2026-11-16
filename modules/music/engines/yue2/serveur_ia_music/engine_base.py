"""Contract between the gRPC layer and the engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from serveur_ia_diffsynth.jobs import Job
from serveur_ia_engine.proto.music.v1 import music_pb2


@dataclass(frozen=True, slots=True)
class SongOutput:
    output_path: str
    duration_seconds: float
    seed: int
    abc_score: str  # given or generated; empty with cot=off
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoreOutput:
    abc_score: str
    seed: int
    metrics: dict[str, Any] = field(default_factory=dict)


class MusicEngine(Protocol):
    family: str
    model_ids: tuple[str, ...]

    def load(self) -> None:
        """Verify the weights, import the stack, install the patches, warm the caches. Raises on a broken install."""

    def models(self) -> list[music_pb2.MusicModelInfo]: ...

    def generate(self, job: Job) -> SongOutput | ScoreOutput:
        """`job.plan.score_only`: write the ABC score only; otherwise write the WAV at `job.plan.output_path`.
        Report through `job` (stages abc, tokens, synthesis, decode); raise `Cancelled` when asked to stop."""

    def loaded_models(self) -> list[tuple[str, int]]:
        """(model id, VRAM bytes) for Describe / Health."""
