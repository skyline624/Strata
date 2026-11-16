"""Where an engine finds its weight files.

The brain starts an engine with `SERVEURIA_MODELS_JSON`: a JSON object {manifest file path: absolute local path}
for ONE manifest model (the one it started the engine for). Engines may need files of several models of their
manifest (a model has a single repo and revision, and the DiT, VAEs and processor do not share one), so a file is
looked up in that JSON first, then under `{SERVEURIA_MODELS_DIR}/<model id>/<file path>`, the layout the model store
writes. Each engine keeps a table of its `ModelFile`s (video: serveur_ia_video/catalog.py).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ModelFile:
    model: str  # manifest model id
    path: str  # path inside the model, as in engine.yaml
    bytes: int
    # False for a file the user may replace by an imported alternative of another size (e.g. a remixed DiT).
    pinned_size: bool = True


class MissingModelFile(FileNotFoundError):
    """A weight file the engine needs is not on disk (the model is not downloaded or not mapped)."""


class ModelPaths:
    """Resolves a `ModelFile` to an absolute path (see the module docstring for the lookup order)."""

    def __init__(self, mapping: Mapping[str, str] | None = None, models_dir: str | Path | None = None) -> None:
        self._mapping = dict(mapping or {})
        self._models_dir = Path(models_dir) if models_dir else None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ModelPaths:
        env = os.environ if env is None else env
        mapping: dict[str, str] = {}
        if file := env.get("SERVEURIA_MODELS_JSON"):
            mapping = json.loads(Path(file).read_text(encoding="utf-8"))
        return cls(mapping, env.get("SERVEURIA_MODELS_DIR"))

    def in_store(self) -> ModelPaths:
        """The same lookup without the JSON mapping, for engines whose models share file paths (YuE2: `model.safetensors`
        in both repositories): the mapping is keyed by path, so it cannot tell them apart. No models dir: unchanged."""
        return ModelPaths({}, self._models_dir) if self._models_dir else self

    def find(self, file: ModelFile) -> Path | None:
        if (mapped := self._mapping.get(file.path)) is not None:
            return Path(mapped)
        if self._models_dir is not None:
            return self._models_dir / file.model / file.path
        return None

    def resolve(self, file: ModelFile, *, check_size: bool = True) -> Path:
        path = self.find(file)
        if path is None or not path.is_file():
            raise MissingModelFile(
                f"{file.path} (model {file.model}) is not on disk: download the model or map it in SERVEURIA_MODELS_JSON"
                + (f" (looked at {path})" if path else "")
            )
        if check_size and file.pinned_size and file.bytes and path.stat().st_size != file.bytes:
            raise MissingModelFile(f"{path} is {path.stat().st_size} bytes, expected {file.bytes}: incomplete download?")
        return path

    def resolve_dir(self, files: tuple[ModelFile, ...]) -> Path:
        """One directory holding all `files`: the common parent when they already share it, else a symlink farm.

        DiffSynth and transformers load a processor / tokenizer from a directory; the model store may have put the
        files elsewhere (an import maps each file to any local path)."""
        paths = [self.resolve(f) for f in files]
        if len({p.parent for p in paths}) == 1 and all(p.name == Path(f.path).name for p, f in zip(paths, files, strict=True)):
            return paths[0].parent
        import tempfile

        farm = Path(tempfile.mkdtemp(prefix="diffsynth-dir-"))
        for p, f in zip(paths, files, strict=True):
            (farm / Path(f.path).name).symlink_to(p)
        return farm
