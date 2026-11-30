# References (phase 0.2)

Everything needed to rebuild the engines exactly as they ran on the reference host (`serveur-ia`, 2× RTX 3090, compute capability 8.6, driver 615.71.09, Ubuntu 24.04) on 2026-11-16.

## Legacy system snapshot

- `serveur-gestion` pushed at `a516160`, `studio-sequences` at `15ca692`, `resume_transcription` local changes saved on branch `serveur-etat-2026-11-16`.
- Server-only glue archived in [`deploy/legacy/`](../deploy/legacy/): compose overrides (audio, studio), gestion compose, systemd units (Strata, Maya, `demande-systeme`).

## Strata (LLM engine)

- Upstream: `https://github.com/Niko1221/Strata`, commit `146df3c468739147f520ac3816de806f71232571` (2026-11-07), CMake project `strata` 0.1.58 (source v0.2.12).
- Running binary: prebuilt `strata-engine-0.1.58-linux-x86_64-cuda-cuda13.tar.gz`, sha256 `bbbfa8260125b94591cae30747cb0e4a9cee26d9cb0b2e284e33000c91509d54`.
- Service layer: Python `serve/server.py --engine strata --config <json> --port <p>` (OpenAI + Anthropic HTTP API).
- Config in production: `/mnt/donnees/strata/strata-ista-iq3_s.json` (normal, context 262144, parallel 4) and `strata-ista-iq3_s.jeu.json` (game profile, context 65536, reserve 6144 MiB, parallel 2). Both enable vision (`strata-vision` + mmproj) and the experimental speed projection control vector.
- Model: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09`:

| File | Bytes | sha256 |
|---|---|---|
| `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54817524224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28800138432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 907543008 | `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0` |

  Local paths: `/mnt/donnees/strata/modeles/ista/...`, plus derived `packs/ista-iq3_s`, `mtp/rt` and `source/data/expert-profile.bin`.

## Maya (LLM engine)

- Current integrated source: `https://github.com/skyline624/project-maya`, branch `drama3`, commit `0e53db515da995df0c075e0ffb069b950db1adf4` (v1.1.86), tree `8bdf6db316061097586aafb67c4d85346dba85e6`. The details below describe the historical reference-host snapshot, not the new build.
- Upstream: `https://github.com/mw00/project-maya`, commit `22fc101f2c109b7e7174c975ff3c2d8e9ce0a867` (v1.1.56, 2026-11-06). Derived from Strata (CMake project `strata` 0.1.27), MIT.
- Build: `maya-toolchain:cuda13-nvtx` image, CMake + Ninja, `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GGML_DIR=third_party/llama.cpp`, targets `maya-ds4 maya` (see `/mnt/donnees/maya/compiler-v1.1.56.sh`).
- Working config: `source-v1.1.56/maya-maya-s24.json` — binary `build/maya`, `--glm-pack models/Maya-S24/pack`, context 262144, both GPUs, env `STRATA_GLM_CPU_SHARED=1`, model name `glm-5.3-flash`.
- Model present: `GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-0000{1,2,3}-of-00003.gguf` (46.9 + 47.0 + 0.8 GB) and `pack/` in `/mnt/donnees/maya/models/Maya-S24`.
- Not present: the DeepSeek V4.1 Flash abliterated pack referenced by the installed unit (`maya-ds4.json`), and the Huihui GLM variants. They are out of V1 scope.
- Host requirement observed: about 88 GB of host RAM.

## Voice engine (from VoxMind)

- Source: `https://github.com/skyline624/VoxMind`, last commit 2026-07-07 (.NET 10, ONNX Runtime 1.22 CPU, sherpa-onnx 1.12.32).
- Parakeet TDT 0.6b v3 int8 (ONNX), sherpa-onnx diarization (pyannote-3.0 segmentation + 3D-Speaker ERes2Net embeddings), F5-TTS (ONNX export), Kokoro (sherpa-onnx).
