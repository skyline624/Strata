"""DiffSynth-level code vendored from studio-sequences (`src/sequences/infrastructure/`).

Kept with its original French identifiers and comments on purpose: it is tuned against DiffSynth 2.1.8 internals
(module hooks, DiskMap, quantized layers) and was measured on 2x RTX 3090, so a rename would only add risk. Changes
made while vendoring, nothing else:

- imports are relative (`from .memoire import ...`);
- `memoire.py` is reduced to what the vendored files import (the brain owns memory now);
- `h3_multi_gpu.py` lost the thermal pause between batch members (no batches any more), and no longer drops the page
  cache of the files it mounted (`POSIX_FADV_DONTNEED`, made for the 16 GiB studio container; the next call reads them
  from RAM);
- `chargement_direct.py` lost the RAM-reserve hooks (reserve_ram.py is not ported); its `_en_reserve` now asks the page
  cache (mincore) instead, so a warmed file is read from RAM;
- `lora_state.py` is the LoRA state normalisation of `loras.py` (the LoRA catalogue stays in the brain).

Files: h3_multi_gpu (H3 block split + encoder split), h3_tensoriel (tensor parallel H3), ltx_multi_gpu (LTX block
split + tiled decode), chargement_direct (O_DIRECT weight loading), lora_en_place (in-place hot LoRA),
prechargement (layer prefetch). Orchestration around them is rewritten in English in serveur_ia_video (h3.py, ltx.py).
"""
