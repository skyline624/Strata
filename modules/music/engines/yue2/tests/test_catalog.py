"""The catalog against engine.yaml (no yaml library needed) and the manifest rules of the C# ManifestLoader."""

import re
from pathlib import Path

import pytest

from serveur_ia_diffsynth.models import MissingModelFile, ModelPaths
from serveur_ia_music import catalog

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "engine.yaml"
TEXT = MANIFEST.read_text(encoding="utf-8")
FILE_LINE = re.compile(r"^\s+- \{ path: (?P<path>\S+), bytes: (?P<bytes>\d+), sha256: (?P<sha>[0-9a-f]{64}) \}\s*$")
ZERO = "0" * 64


def manifest_models() -> dict[str, dict[str, tuple[int, str]]]:
    """{model id: {path: (bytes, sha256)}}."""
    models: dict[str, dict[str, tuple[int, str]]] = {}
    current = None
    for line in TEXT.splitlines():
        if m := re.match(r"^  - id: (\S+)$", line):
            current = models.setdefault(m.group(1), {})
        elif (m := FILE_LINE.match(line)) and current is not None:
            current[m["path"]] = (int(m["bytes"]), m["sha"])
    return models


def test_catalog_files_are_in_the_manifest_with_the_same_size():
    models = manifest_models()
    for file in (*catalog.WEIGHTS, *catalog.SMALL):
        assert models[file.model][file.path][0] == file.bytes, file


def test_every_manifest_file_is_known_to_the_catalog():
    known = {(f.model, f.path) for f in (*catalog.WEIGHTS, *catalog.SMALL)}
    assert {(model, path) for model, files in manifest_models().items() for path in files} == known


def test_the_two_models_share_a_path_so_the_engine_must_not_use_the_json_mapping():
    assert catalog.MOT.path == catalog.VAE.path and catalog.MOT.model != catalog.VAE.model


def test_the_small_files_are_pinned_by_the_fetch_script():
    script = (ROOT / "scripts" / "fetch-small-files.sh").read_text(encoding="utf-8")
    for file in catalog.SMALL:
        assert re.search(rf"^{re.escape(file.path)} {file.bytes} [0-9a-f]{{40}}$", script, re.M), file
    assert "REVISION=14fc6c6f146441b1dd6363fcb2e01e82a6914cb7\n" in script and "m-a-p/YuE2-3B/resolve/$REVISION" in script


def test_unchecked_hashes_are_only_the_files_the_fetch_script_can_fill():
    zero = {path for files in manifest_models().values() for path, (_, sha) in files.items() if sha == ZERO}
    assert zero <= {f.path for f in catalog.SMALL}
    assert all(sha != ZERO for path, (_, sha) in manifest_models()[catalog.MODEL].items() if path == "model.safetensors")
    assert all(sha != ZERO for _, sha in manifest_models()[catalog.VAE_MODEL].values())


def test_manifest_follows_the_loader_rules():
    """Same checks as ServeurIa.Infrastructure.Engines.ManifestLoader (also run through the real loader by hand)."""
    top = re.findall(r"^([A-Za-z]+):", TEXT, re.M)
    assert top == ["id", "module", "version", "runtime", "requirements", "profiles", "models"]
    assert re.search(r"^id: music-yue2$", TEXT, re.M) and re.search(r"^module: music$", TEXT, re.M)
    assert re.search(r"^version: \d+\.\d+\.\d+$", TEXT, re.M)
    assert "kind: python-venv" in TEXT and '- "{engineDir}/.venv/bin/python"' in TEXT and "serveur_ia_music" in TEXT
    assert re.search(r'minComputeCapability: "\d+\.\d+"', TEXT)
    assert TEXT.count("  - id: ") == TEXT.count("    repo: ") == TEXT.count("    revision: ") == 2
    assert re.findall(r"^    revision: ([0-9a-f]{40})$", TEXT, re.M) == [
        "14fc6c6f146441b1dd6363fcb2e01e82a6914cb7", "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a"]
    assert re.findall(r"^    repo: (\S+)$", TEXT, re.M) == ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae"]
    assert len(re.findall(r"license: \{ id: \S+, url: \"https://", TEXT)) == 2
    assert sum(len(f) for f in manifest_models().values()) == TEXT.count("sha256:")  # every file line parsed
    assert all(size > 0 for files in manifest_models().values() for size, _ in files.values())


def test_manifest_requirements_and_licence():
    assert "gpus: { min: 1, max: 1 }" in TEXT and "maxConcurrency: 1" in TEXT
    assert re.search(r"vramMibPerGpu: 15000\b", TEXT) and re.search(r"hostRamMib: \d+", TEXT) and "ESTIMATE" in TEXT
    assert re.search(r"startupTimeoutSeconds: 300\b", TEXT)
    assert TEXT.count("license: { id: cc-by-nc-4.0,") == 2 and "non-commercial" in TEXT


def test_requirements_pin_the_shared_stack_with_what_yue2_imports():
    lines = (ROOT.parents[3] / "engines" / "diffsynth-common" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for pin in ("torch==2.13.0+cu130", "diffsynth[audio,quant]==2.1.8", "tiktoken==0.14.0", "soundfile==0.14.0", "numpy==2.5.3"):
        assert pin in lines


# --- file lookup -------------------------------------------------------------------------------------------------------


def test_each_file_is_read_from_its_own_model_folder_despite_the_json_mapping(tmp_path):
    mot = tmp_path / "yue2-3b" / "model.safetensors"
    vae = tmp_path / "yue2-vae" / "model.safetensors"
    for path, size in ((mot, catalog.MOT.bytes), (vae, catalog.VAE.bytes)):
        path.parent.mkdir(parents=True)
        with path.open("wb") as f:
            f.truncate(size)  # sparse: only the size is checked here
    # the brain started the engine for yue2-3b: its JSON maps "model.safetensors" to the 3B file
    paths = ModelPaths({"model.safetensors": str(mot)}, tmp_path)
    assert paths.find(catalog.VAE) == mot  # the trap the plain lookup falls into
    store = paths.in_store()
    assert store.resolve(catalog.MOT) == mot and store.resolve(catalog.VAE) == vae


def test_without_a_models_dir_the_mapping_is_all_there_is(tmp_path):
    paths = ModelPaths({"qwen.tiktoken": str(tmp_path / "t")})
    assert paths.in_store() is paths


def test_a_missing_or_truncated_file_is_refused(tmp_path):
    store = ModelPaths({}, tmp_path).in_store()
    with pytest.raises(MissingModelFile, match="not on disk"):
        store.resolve(catalog.TOKENIZER)
    (tmp_path / "yue2-3b").mkdir()
    (tmp_path / "yue2-3b" / "qwen.tiktoken").write_bytes(b"short")
    with pytest.raises(MissingModelFile, match="expected 2561218"):
        store.resolve(catalog.TOKENIZER)
