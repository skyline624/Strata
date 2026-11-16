"""Shared base of the DiffSynth engines (video and image now; the music engine imports it too).

- models:  ModelFile, ModelPaths (SERVEURIA_MODELS_JSON, then SERVEURIA_MODELS_DIR/<model id>/<path>), MissingModelFile
- jobs:    Job (stage/step progress, cooperative cancel, metrics), Cancelled, GPU helpers (release_gpu, peak_memory,
           vram_limit_gib, placement_config, to_cpu)
- runtime: install_patches, check_weights, warm_page_cache, require_cuda
- lora:    apply_lora
- errors:  status_for (exception -> gRPC status)
- service: GenerationService (start-up state, one generation at a time, event streaming, cancel)
- native:  code vendored from studio-sequences: multi-GPU splits, direct weight loading, in-place LoRA, prefetch
"""

__version__ = "0.1.0"
