"""The catalog against engine.yaml (no yaml library needed), the manifest rules of the C# ManifestLoader, DiT resolution."""

import re
from pathlib import Path

import pytest

from serveur_ia_diffsynth.models import MissingModelFile, ModelFile, ModelPaths
from serveur_ia_image import catalog

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "engine.yaml"
TEXT = MANIFEST.read_text(encoding="utf-8")
FILE_LINE = re.compile(r"^\s+- \{ path: (?P<path>\S+), bytes: (?P<bytes>\d+), sha256: (?P<sha>[0-9a-f]{64}) \}\s*$")


def manifest_files() -> dict[str, int]:
    return {m["path"]: int(m["bytes"]) for line in TEXT.splitlines() if (m := FILE_LINE.match(line))}


def test_catalog_files_are_in_the_manifest_with_the_same_size():
    manifest = manifest_files()
    for file in (*catalog.DIT_SHARDS, *catalog.WEIGHTS, *catalog.PROCESSOR):
        assert manifest.get(file.path) == file.bytes, file


def test_every_manifest_file_is_known_to_the_catalog():
    assert set(manifest_files()) == {f.path for f in (*catalog.DIT_SHARDS, *catalog.WEIGHTS, *catalog.PROCESSOR)}


def test_the_processor_is_pinned_by_the_fetch_script():
    script = (ROOT / "scripts" / "fetch-processor.sh").read_text(encoding="utf-8")
    for file in catalog.PROCESSOR:
        name = file.path.removeprefix("processor/")
        assert re.search(rf"^{re.escape(name)} {file.bytes} [0-9a-f]{{40}}([0-9a-f]{{24}})?$", script, re.M), file


def test_manifest_follows_the_loader_rules():
    """Same checks as ServeurIa.Infrastructure.Engines.ManifestLoader (also run through the real loader by hand)."""
    top = re.findall(r"^([A-Za-z]+):", TEXT, re.M)
    assert top == ["id", "module", "version", "runtime", "requirements", "profiles", "models"]
    assert re.search(r"^id: image-qwen$", TEXT, re.M) and re.search(r"^module: image$", TEXT, re.M)
    assert re.search(r"^version: \d+\.\d+\.\d+$", TEXT, re.M)
    assert "kind: python-venv" in TEXT and '- "{engineDir}/.venv/bin/python"' in TEXT and "serveur_ia_image" in TEXT
    assert re.search(r'minComputeCapability: "\d+\.\d+"', TEXT)
    assert TEXT.count("  - id: ") == TEXT.count("    repo: ") == TEXT.count("    revision: ") == 1
    assert re.search(r"^    revision: [0-9a-f]{40}$", TEXT, re.M)
    assert re.search(r"license: \{ id: \S+, url: \"https://", TEXT)
    assert len(manifest_files()) == TEXT.count("sha256:")  # every file line parsed: a 64-hex sha256 each
    assert all(size > 0 for size in manifest_files().values())


def test_manifest_requirements_and_licence():
    assert "gpus: { min: 1, max: 2 }" in TEXT
    assert "preferAvailableGpus: true" in TEXT and "maxConcurrency: 1" in TEXT
    assert "idleTimeoutSeconds: 0" in TEXT
    assert re.search(r"vramMibPerGpu: \d+", TEXT) and re.search(r"hostRamMib: \d+", TEXT)
    assert re.search(r"startupTimeoutSeconds: [1-9]\d*", TEXT)
    assert "license: { id: qwen-research," in TEXT and "Qwen-Image-2.1/blob/" in TEXT and "non-commercial" in TEXT


def test_manifest_uses_the_official_dit_not_noctq():
    assert "transformer/diffusion_pytorch_model-00001-of-00002.safetensors" in manifest_files()
    assert "repo: Qwen/Qwen-Image-2.1" in TEXT
    assert not re.search(r"(?m)^\s+- \{ path: .*noctq", TEXT, re.I)


def test_requirements_pin_the_shared_stack():
    lines = (ROOT.parents[3] / "engines" / "diffsynth-common" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for pin in ("torch==2.13.0+cu130", "diffsynth[audio,quant]==2.1.8", "pillow==13.0.0"):
        assert pin in lines


# --- DiT resolution (tiny stand-ins for the shards) --------------------------------------------------------------------


@pytest.fixture
def shards(monkeypatch):
    tiny = tuple(ModelFile(f.model, f.path, size, pinned_size=False) for f, size in zip(catalog.DIT_SHARDS, (100, 40), strict=True))
    monkeypatch.setattr(catalog, "DIT_SHARDS", tiny)
    return tiny


def make(root: Path, file: ModelFile, size: int | None = None) -> Path:
    path = root / file.model / file.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * (file.bytes if size is None else size))
    return path


def test_official_dit_is_the_two_shards_in_order(tmp_path, shards):
    first, second = (make(tmp_path, f) for f in shards)
    assert catalog.resolve_dit(ModelPaths({}, tmp_path)) == [first, second]


def test_an_imported_single_file_dit_replaces_both_shards(tmp_path, shards):
    make(tmp_path, shards[1])  # the official second shard is on disk too: it must be ignored
    noctq = tmp_path / "noctq-v4-base-bf16.safetensors"
    noctq.write_bytes(b"\x00" * 70)
    paths = ModelPaths({shards[0].path: str(noctq)}, tmp_path)
    assert catalog.resolve_dit(paths) == [noctq]


def test_incomplete_or_missing_dit_is_refused(tmp_path, shards):
    with pytest.raises(MissingModelFile, match="not on disk"):
        catalog.resolve_dit(ModelPaths({}, tmp_path))
    make(tmp_path, shards[0])
    with pytest.raises(MissingModelFile, match="not on disk"):
        catalog.resolve_dit(ModelPaths({}, tmp_path))
    make(tmp_path, shards[1], size=10)
    with pytest.raises(MissingModelFile, match="expected 40"):
        catalog.resolve_dit(ModelPaths({}, tmp_path))
