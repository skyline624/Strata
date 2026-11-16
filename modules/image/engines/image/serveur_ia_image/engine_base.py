"""Contract between the gRPC layer and the engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from serveur_ia_diffsynth.jobs import Job
from serveur_ia_engine.proto.image.v1 import image_pb2


@dataclass(frozen=True, slots=True)
class GenerationOutput:
    images: tuple[image_pb2.GeneratedImage, ...]
    metrics: dict[str, Any] = field(default_factory=dict)


class ImageEngine(Protocol):
    family: str
    model_ids: tuple[str, ...]

    def load(self) -> None:
        """Verify the weights, import the stack, install the patches, warm the caches. Raises on a broken install."""

    def models(self) -> list[image_pb2.ImageModelInfo]: ...

    def generate(self, job: Job) -> GenerationOutput:
        """Write the PNG files into `job.plan.output_dir`, `job.emit` one `ImageEvent(image=...)` per finished image,
        report through `job`; raise `Cancelled` when asked to stop."""

    def loaded_models(self) -> list[tuple[str, int]]:
        """(model id, VRAM bytes) for Describe / Health."""
