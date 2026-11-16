"""Model files of the image engine (paths and sizes as pinned in engine.yaml).

`tests/test_catalog.py` keeps this table and the manifest in step. Lookup logic: serveur_ia_diffsynth.models."""

from __future__ import annotations

from pathlib import Path

from serveur_ia_diffsynth.models import MissingModelFile, ModelFile, ModelPaths

MODEL = "qwen-image-2.1"

# The official DiT (diffusers layout, two shards). Sizes are not enforced: an imported alternative DiT (the converted
# NoctQ V4, one file) is mapped on the first shard and has another size, see resolve_dit.
DIT_SHARDS = (
    ModelFile(MODEL, "transformer/diffusion_pytorch_model-00001-of-00002.safetensors", 9968332504, pinned_size=False),
    ModelFile(MODEL, "transformer/diffusion_pytorch_model-00002-of-00002.safetensors", 4261951904, pinned_size=False),
)
TEXT_ENCODER = (
    ModelFile(MODEL, "text_encoder/model-00001-of-00004.safetensors", 4998056552),
    ModelFile(MODEL, "text_encoder/model-00002-of-00004.safetensors", 4915962464),
    ModelFile(MODEL, "text_encoder/model-00003-of-00004.safetensors", 4915962496),
    ModelFile(MODEL, "text_encoder/model-00004-of-00004.safetensors", 2704357976),
)
VAE = ModelFile(MODEL, "vae/diffusion_pytorch_model.safetensors", 1350989512)
# Not in engine.yaml (small files outside Git LFS: Hugging Face gives their git blob id but no sha256, see the header of
# engine.yaml). Sizes and blob ids are pinned in scripts/fetch-processor.sh.
PROCESSOR = tuple(
    ModelFile(MODEL, f"processor/{name}", size)
    for name, size in (
        ("added_tokens.json", 707),
        ("chat_template.jinja", 5292),
        ("merges.txt", 1671853),
        ("preprocessor_config.json", 782),
        ("special_tokens_map.json", 613),
        ("tokenizer.json", 11422654),
        ("tokenizer_config.json", 5445),
        ("video_preprocessor_config.json", 817),
        ("vocab.json", 2776833),
    )
)

WEIGHTS = (*TEXT_ENCODER, VAE)  # the DiT is resolved apart


def resolve_dit(paths: ModelPaths) -> list[Path]:
    """Files DiffSynth loads as the DiT: the two official shards, or the single file an import mapped on the first
    shard (any size other than the shard's own marks the alternative; the second shard is then ignored)."""
    first = paths.resolve(DIT_SHARDS[0], check_size=False)
    if first.stat().st_size != DIT_SHARDS[0].bytes:
        return [first]
    second = paths.resolve(DIT_SHARDS[1], check_size=False)
    if second.stat().st_size != DIT_SHARDS[1].bytes:
        raise MissingModelFile(f"{second} is {second.stat().st_size} bytes, expected {DIT_SHARDS[1].bytes}: incomplete download?")
    return [first, second]
