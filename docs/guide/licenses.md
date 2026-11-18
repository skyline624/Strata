# Model and software licences

serveur-ia is MIT licensed ([LICENSE](../../LICENSE)). The models it runs are not: each has its own terms, shown in the
console before a download and recorded when an administrator accepts them (`POST /api/models/{engine}/{model}/accept-license`).
Importing files you already have does not ask again: the terms still apply to you.

## Models in the manifests

| Engine | Model | Licence | What to know |
|---|---|---|---|
| strata | Qwen3.8-Flash-Next, IQ3_S (ISTA-DASLab GGUF) | Apache-2.0 | Qwen community terms may apply to derived weights: read the model card |
| maya | GLM-5.3-Flash, Maya-S24 | MIT | Check the model card of the quantised release |
| voice | Parakeet TDT 0.6b v3 int8 (ASR) | CC-BY-4.0 | Attribution required |
| voice | 3D-Speaker ERes2Net (speaker embeddings) | Apache-2.0 | |
| voice | pyannote segmentation 3.0 | MIT | |
| voice | Kokoro multi-lang v1.0 (TTS) | Apache-2.0 | |
| voice | **F5-TTS English export** (voice cloning) | **CC-BY-NC-4.0** | **Non-commercial use only.** Cloning a voice with it for a commercial product or service is not allowed |

F5-TTS is the only model in the default set that forbids commercial use. It is loaded only when a speech request carries a
reference audio. If your use is commercial, do not download `f5-tts-en` (the engine then refuses cloning requests and
Kokoro voices keep working), or replace it with an export whose licence fits.

Other models the engines can run (Maya also ships licence files for DeepSeek V4.1, MiniMax M3.1 and Qwen: see
`modules/llm/engines/maya/LICENSE.*`) are governed by the licences of those models, not by this repository.

## Software

Strata and Maya are MIT, derived from llama.cpp and ggml (MIT). Their notices and the libraries they carry are in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). The voice engine uses ONNX Runtime (MIT) with the NVIDIA CUDA and
cuDNN runtimes, which are under NVIDIA's licence: the image is built on `nvidia/cuda`, and the Strata/Maya artifacts carry
the CUDA 13 runtime libraries (`libcublas`, `libcudart`) under NVIDIA's CUDA EULA. sherpa-onnx is Apache-2.0.

## Services (separate processes)

The Search module ([search.md](search.md)) starts two companion containers from compose profile `search`. They are
separate programs that the brain talks to over HTTP and WebSocket: nothing of them is linked into, vendored in or copied
to this repository or to the serveur-ia image.

| Service | Image | Licence | What to know |
|---|---|---|---|
| SearXNG (metasearch) | `searxng/searxng`, official image, unmodified, pinned by digest in `deploy/compose.yaml` | **AGPL-3.0** | Run as is in its own container, reached over HTTP/JSON. Only its configuration (`deploy/searxng/settings.yml`) is shipped here. Sources: <https://github.com/searxng/searxng>. If you patch SearXNG and offer it to others, the AGPL requires you to publish your patch |
| Playwright browsers (headless Chromium for JavaScript pages) | `mcr.microsoft.com/playwright`, official Microsoft image, pinned by digest in `deploy/playwright/Dockerfile`, plus the `playwright-core` npm package | Apache-2.0 (Playwright); Chromium: BSD-3-Clause and the licences of its components | The image is Microsoft's; the build only adds `playwright-core` |

The .NET client the brain uses to drive the browser (Microsoft.Playwright, MIT) and the other libraries of the module are
listed in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md). Using SearXNG and the engines it queries is subject to
the terms of those search engines and of the pages you read.

## OSINT companion

The OSINT module drives SpiderFoot 4.0.0 (MIT, copyright 2022 Steve Micallef), built from its pinned source into a separate image
(`deploy/osint`); it is not part of the serveur-ia image. SpiderFoot's modules call third-party services under their own terms and
quotas, and 82 of them need your own API key: see [OSINT](osint.md).

## Your responsibility

Using a model through serveur-ia does not change its licence. Keep the attribution that CC-BY models require when you
publish what they produce, and check the terms of any model you add.
