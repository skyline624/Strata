"""Model file lookup, and the catalog against the two engine.yaml (no yaml library needed)."""

import json
import re
from pathlib import Path

import pytest

from serveur_ia_diffsynth.models import MissingModelFile, ModelFile, ModelPaths
from serveur_ia_video import catalog

ROOT = Path(__file__).resolve().parents[1]
FILE_LINE = re.compile(r"^\s+- \{ path: (?P<path>\S+), bytes: (?P<bytes>\d+), sha256: (?P<sha>[0-9a-f]{64}) \}\s*$")
MODEL_LINE = re.compile(r"^  - id: (?P<id>\S+)\s*$")


def manifest_files(family: str) -> dict[tuple[str, str], int]:
    """{(model id, file path): bytes} read from <family>/engine.yaml."""
    files, model = {}, None
    for line in (ROOT / family / "engine.yaml").read_text(encoding="utf-8").splitlines():
        if m := MODEL_LINE.match(line):
            model = m["id"]
        elif (m := FILE_LINE.match(line)) and model:
            files[(model, m["path"])] = int(m["bytes"])
    return files


@pytest.mark.parametrize(("family", "table"), [("h3", catalog.H3_FILES), ("ltx", catalog.LTX_FILES)])
def test_catalog_files_are_in_the_manifest_with_the_same_size(family, table):
    manifest = manifest_files(family)
    for file in table:
        assert manifest.get((file.model, file.path)) == file.bytes, file


def test_every_manifest_file_is_known_to_the_catalog():
    known = {(f.model, f.path) for f in (*catalog.H3_FILES, *catalog.LTX_FILES, catalog.H3_TURBO_LORA)}
    for family in ("h3", "ltx"):
        assert set(manifest_files(family)) <= known


def test_manifest_models_have_one_repo_and_revision_each():
    for family in ("h3", "ltx"):
        text = (ROOT / family / "engine.yaml").read_text(encoding="utf-8")
        assert text.count("  - id: ") == text.count("    repo: ") == text.count("    revision: ")
        assert re.search(r"^id: video-" + family + r"$", text, re.M)
        assert re.search(r"^module: video$", text, re.M)


def test_manifest_requirements_match_the_spec():
    h3 = (ROOT / "h3" / "engine.yaml").read_text(encoding="utf-8")
    ltx = (ROOT / "ltx" / "engine.yaml").read_text(encoding="utf-8")
    assert "gpus: { min: 2, max: 2 }" in h3 and "gpus: { min: 2, max: 2 }" in ltx
    assert 'SERVEURIA_VIDEO_PLACEMENT: "reparti"' in ltx
    assert "hostRamMib: 32000" in h3 and "hostRamMib: 16000" in ltx  # measured on the server, see the manifests
    for text in (h3, ltx):
        assert "vramMibPerGpu: 22000" in text
        assert "maxConcurrency: 1" in text and "startupTimeoutSeconds: 600" in text
        assert "kind: python-venv" in text


def test_ltx_manifest_uses_the_official_dit_not_the_remix():
    text = (ROOT / "ltx" / "engine.yaml").read_text(encoding="utf-8")
    assert "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors" in text
    assert "Stuubs/" not in text and "repo: Lightricks/LTX-2.5" in text


def test_requirements_pin_the_studio_sequences_stack():
    lines = (ROOT.parents[3] / "engines" / "diffsynth-common" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for pin in ("torch==2.13.0+cu130", "diffsynth[audio,quant]==2.1.8", "sageattention==1.0.6"):
        assert pin in lines


# --- lookup ------------------------------------------------------------------------------------------------------------


def make(tmp_path: Path, file: ModelFile, size: int | None = None) -> Path:
    path = tmp_path / file.model / file.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * (file.bytes if size is None else size))
    return path


SMALL = ModelFile("m", "dir/weights.bin", 16)


def test_json_mapping_wins_over_the_models_dir(tmp_path):
    elsewhere = tmp_path / "x.bin"
    elsewhere.write_bytes(b"\0" * 16)
    make(tmp_path / "models", SMALL)
    paths = ModelPaths({"dir/weights.bin": str(elsewhere)}, tmp_path / "models")
    assert paths.resolve(SMALL) == elsewhere


def test_models_dir_layout_is_model_id_then_file_path(tmp_path):
    expected = make(tmp_path, SMALL)
    assert ModelPaths({}, tmp_path).resolve(SMALL) == expected


def test_missing_file_names_the_model(tmp_path):
    with pytest.raises(MissingModelFile, match="model m"):
        ModelPaths({}, tmp_path).resolve(SMALL)
    with pytest.raises(MissingModelFile):
        ModelPaths().resolve(SMALL)


def test_truncated_file_is_refused(tmp_path):
    make(tmp_path, SMALL, size=8)
    with pytest.raises(MissingModelFile, match="expected 16"):
        ModelPaths({}, tmp_path).resolve(SMALL)


def test_an_imported_alternative_dit_may_have_another_size(tmp_path):
    other = tmp_path / "remix.safetensors"
    other.write_bytes(b"\0" * 10)
    paths = ModelPaths({catalog.LTX_DIT.path: str(other)})
    assert paths.resolve(catalog.LTX_DIT) == other


def test_from_env_reads_the_models_json(tmp_path):
    listing = tmp_path / "models.json"
    listing.write_text(json.dumps({"dir/weights.bin": "/data/w.bin"}), encoding="utf-8")
    paths = ModelPaths.from_env({"SERVEURIA_MODELS_JSON": str(listing), "SERVEURIA_MODELS_DIR": str(tmp_path)})
    assert paths.find(SMALL) == Path("/data/w.bin")
    other = ModelFile("m2", "other.bin", 1)
    assert paths.find(other) == tmp_path / "m2" / "other.bin"
    assert ModelPaths.from_env({}).find(SMALL) is None


def test_resolve_dir_returns_the_shared_folder_or_a_symlink_farm(tmp_path):
    files = tuple(ModelFile("m", f"proc/{n}", 3) for n in ("a.json", "b.json"))
    for f in files:
        make(tmp_path, f)
    assert ModelPaths({}, tmp_path).resolve_dir(files) == tmp_path / "m" / "proc"

    scattered = {}
    for i, f in enumerate(files):
        target = tmp_path / f"s{i}" / f.path.split("/")[-1]
        target.parent.mkdir()
        target.write_bytes(b"\0" * 3)
        scattered[f.path] = str(target)
    try:
        farm = ModelPaths(scattered).resolve_dir(files)
    except OSError:  # no symlink privilege (Windows without developer mode)
        pytest.skip("symlinks not available")
    assert sorted(p.name for p in farm.iterdir()) == ["a.json", "b.json"]
