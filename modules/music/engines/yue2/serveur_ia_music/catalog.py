"""Model files of the music engine (paths and sizes as pinned in engine.yaml).

`tests/test_catalog.py` keeps this table and the manifest in step. Lookup logic: serveur_ia_diffsynth.models.

Two repositories, hence two manifest models; both ship a `model.safetensors`, so the files are looked up in the model store
only (`ModelPaths.in_store`), never through SERVEURIA_MODELS_JSON, which is keyed by path."""

from __future__ import annotations

from serveur_ia_diffsynth.models import ModelFile

MODEL = "yue2-3b"  # the model the brain lists; the VAE below is its second, required half
VAE_MODEL = "yue2-vae"

MOT = ModelFile(MODEL, "model.safetensors", 7261441640)  # the MoT (BF16): score, semantic tokens and acoustic latents
VAE = ModelFile(VAE_MODEL, "model.safetensors", 530512720)  # the decoder (FP32): latents to 48 kHz stereo
# Small files: Hugging Face gives their git blob id only (no sha256), pinned in scripts/fetch-small-files.sh.
TOKENIZER = ModelFile(MODEL, "qwen.tiktoken", 2561218)
GENERATION_CONFIG = ModelFile(MODEL, "yue2_generation_config.json", 466)

WEIGHTS = (MOT, VAE)
SMALL = (TOKENIZER, GENERATION_CONFIG)
