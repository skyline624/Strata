"""Model files of the two video engines (paths and sizes as pinned in h3/engine.yaml and ltx/engine.yaml).

`tests/test_catalog.py` keeps this table and the manifests in step. Lookup logic: serveur_ia_diffsynth.models."""

from __future__ import annotations

from serveur_ia_diffsynth.models import ModelFile

# --- MiniMax H3 -----------------------------------------------------------------------------------------------------

H3_MODEL = "minimax-h3"
H3_SUPPORT_MODEL = "minimax-h3-support"
H3_TURBO_MODEL = "minimax-h3-turbo"
H3_PROCESSOR_DIR = "FL2VA/processor"

H3_DIT_FL2VA = ModelFile(H3_MODEL, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20970379616, pinned_size=False)
H3_DIT_REF2VA = ModelFile(H3_MODEL, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616, pinned_size=False)
H3_TEXT_ENCODER = ModelFile(H3_MODEL, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27141342152)
H3_VIDEO_VAE = ModelFile(H3_SUPPORT_MODEL, "FL2VA/video_vae/source/model.safetensors", 10415548320)
H3_AUDIO_VAE = ModelFile(H3_SUPPORT_MODEL, "FL2VA/audio_vae/model.safetensors", 605429308)
H3_TURBO_LORA = ModelFile(H3_TURBO_MODEL, "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors", 1383677768)
# Not in engine.yaml (no sha256 known, see its header); sizes and git blob ids are pinned in scripts/fetch-processor.sh.
H3_PROCESSOR = tuple(
    ModelFile(H3_SUPPORT_MODEL, f"{H3_PROCESSOR_DIR}/{name}", size)
    for name, size in (
        ("chat_template.json", 5499),
        ("merges.txt", 1671839),
        ("preprocessor_config.json", 390),
        ("tokenizer.json", 7032403),
        ("tokenizer_config.json", 11003),
        ("video_preprocessor_config.json", 385),
        ("vocab.json", 2776833),
    )
)

# --- LTX-2.5 --------------------------------------------------------------------------------------------------------

LTX_MODEL = "ltx-2.5"
LTX_REPACKAGE_MODEL = "ltx-2.5-repackage"

LTX_DIT = ModelFile(
    LTX_MODEL, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", 21504034224, pinned_size=False
)
LTX_TEXT_ENCODER = ModelFile(
    LTX_MODEL, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", 15372969374
)
LTX_VIDEO_VAE = ModelFile(LTX_MODEL, "vae/ltx-2.5-video-vae-bf16.safetensors", 1472223346)
LTX_AUDIO_VAE = ModelFile(LTX_MODEL, "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540)
LTX_UPSAMPLER = ModelFile(
    LTX_MODEL, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", 995778752
)
LTX_POST_MODULES = ModelFile(LTX_REPACKAGE_MODEL, "text_encoder_post_modules.safetensors", 6344492752)
LTX_TOKENIZER = ModelFile(LTX_REPACKAGE_MODEL, "tokenizer/tokenizer.json", 32169626)
LTX_TOKENIZER_CONFIG = ModelFile(LTX_REPACKAGE_MODEL, "tokenizer/tokenizer_config.json", 2749)

H3_FILES = (
    H3_DIT_FL2VA, H3_DIT_REF2VA, H3_TEXT_ENCODER, H3_VIDEO_VAE, H3_AUDIO_VAE, *H3_PROCESSOR,
)
LTX_FILES = (
    LTX_DIT, LTX_TEXT_ENCODER, LTX_VIDEO_VAE, LTX_AUDIO_VAE, LTX_UPSAMPLER, LTX_POST_MODULES, LTX_TOKENIZER,
    LTX_TOKENIZER_CONFIG,
)
