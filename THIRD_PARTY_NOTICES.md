# Third-party notices

This repository includes code from third-party projects. Each keeps its own licence file, listed below. The full licence texts stay next to the code; do not remove them.

## LLM engines (imported with `git subtree`, see [docs/subtree.md](docs/subtree.md))

| Component | Path | Licence | Copyright |
|---|---|---|---|
| Strata | `modules/llm/engines/strata` (`LICENSE`) | MIT | 2026 Niko1221 and the Strata contributors |
| Project Maya | `modules/llm/engines/maya` (`LICENSE`) | MIT | 2026 Peasant Smith and the Project Maya contributors; 2026 Niko1221 and the Strata contributors |

Both are derived from llama.cpp and ggml (MIT, "The ggml authors", 2023-2026).

### Third-party code inside Strata (`modules/llm/engines/strata/third_party/`)

| Directory | Origin | Licence | Notes |
|---|---|---|---|
| `ggml` | ggml / llama.cpp | MIT, 2023-2026 The ggml authors | `LICENSE` |
| `antirez-ds4` | github.com/antirez/ds4 | MIT, 2026 The ds4.c authors; 2023-2026 The ggml authors; 2023 DeepSeek | `LICENSE`, `NOTICE.md` |
| `libstrix` | github.com/asf0/libstrix | MIT, asf0 and the libstrix contributors | `NOTICE.md` only (licence text is upstream) |
| `project-maya` | github.com/mw00/project-maya | MIT, 2026 Peasant Smith and the Project Maya contributors | `LICENSE`, `NOTICE.md` |
| `sfnx` | github.com/johnfink8/sfnx | MIT, 2026 John Fink | `LICENSE`, `NOTICE.md` |

### Third-party code inside Maya (`modules/llm/engines/maya/third_party/`)

| Directory | Origin | Licence | Notes |
|---|---|---|---|
| `ggml` | ggml / llama.cpp | MIT, 2023-2026 The ggml authors | `LICENSE` |
| `beellama.cpp` | llama.cpp fork by Anbeeld | MIT, 2023-2026 The ggml authors, Anbeeld | `LICENSE` |
| `exllamav3` | github.com/turboderp-org/exllamav3 | MIT, 2025 Turboderp | `LICENSE` |

### Model licences shipped with Maya (`modules/llm/engines/maya/`)

These files describe the terms of the models the engine can run. They are not code licences.

- `LICENSE.deepseek-v41`: MIT, 2023 DeepSeek.
- `LICENSE.minimax-m31`: MiniMax Community License, 2026 MiniMax.
- `LICENSE.qwen-community-1.0`: Qwen Community License 1.0, 2026 Qwen.

## Qwen3-TTS ONNX inference

The voice engine adapts the [onnx-community Qwen3-TTS inference script](https://huggingface.co/onnx-community/Qwen3-TTS-12Hz-1.7B-Base/blob/16ec6f3335d919e0e007d825a6f47fdd2cd77594/inference.py).
The code and its Apache-2.0 licence are under `modules/audio/engines/voice/ServeurIa.Engines.Voice/Tts/`.

## Fonts and libraries of the Music module (`modules/music/ServeurIa.Modules.Music`)

| Component | Where | Licence | Copyright |
|---|---|---|---|
| Audiowide (font, used for the playlist thumbnails) | `modules/music/ServeurIa.Modules.Music/Fonts/Audiowide-Regular.ttf`, licence text in `Fonts/OFL.txt`; embedded in the assembly; copy for the web thumbnail preview in `web/src/modules/music/fonts/` (with `OFL.txt`) | SIL Open Font License 1.1 | 2012 Brian J. Bonislawsky DBA Astigmatic (AOETI), Reserved Font Name "Audiowide" |
| SkiaSharp (2D drawing, NuGet package, with its Linux native assets) | `Directory.Packages.props` | MIT | Microsoft Corporation, Xamarin Inc. and the SkiaSharp contributors (Skia: BSD-3-Clause, Google Inc.) |

The font is redistributed unmodified and not sold by itself, as the OFL requires. Keep `OFL.txt` next to the font file.

## Services of the Search module (separate containers, not part of this repository)

Run unmodified from their official images, reached over the network. Nothing of them is vendored here.

| Service | Image | Licence | Notes |
|---|---|---|---|
| SearXNG | `searxng/searxng`, pinned by digest in `deploy/compose.yaml` | AGPL-3.0 | Only `deploy/searxng/settings.yml` is ours. Sources: https://github.com/searxng/searxng |
| Playwright browsers | `mcr.microsoft.com/playwright`, pinned by digest in `deploy/playwright/Dockerfile` | Apache-2.0 (Playwright, Microsoft Corporation); Chromium: BSD-3-Clause and others | The build adds the `playwright-core` npm package (Apache-2.0) |

## Libraries of the Search module (`modules/search/ServeurIa.Modules.Search`)

NuGet packages, versions in `Directory.Packages.props`.

| Package | Version | Licence | Copyright | Notes |
|---|---|---|---|---|
| AngleSharp | 1.10.4 | MIT | 2013-2026 AngleSharp | HTML parser |
| SmartReader | 0.11.1 | Apache-2.0 | Strumenta | Port of Mozilla Readability (Apache-2.0, Mozilla) |
| PdfPig | 0.1.16 | Apache-2.0 | UglyToad and contributors | PDF text extraction |
| Microsoft.Playwright | 1.64.1 | MIT (client) / Apache-2.0 (driver) | Client LICENSE file: 2020 Darío Kondratiuk, published by Microsoft; driver: Microsoft Corporation | Drives the browser container |
## OSINT companion (`deploy/osint`)

| Component | Where | Licence | Copyright |
|---|---|---|---|
| SpiderFoot 4.0.0 | not in this repository: `deploy/osint/Dockerfile` downloads the tag `v4.0` of github.com/smicallef/spiderfoot, checks its SHA-256 and builds it into a separate image (compose profile `osint`) | MIT | 2022 Steve Micallef |
| Its Python dependencies | installed at build from `deploy/osint/requirements.txt` | each its own (MIT, BSD, Apache-2.0, LGPL for lxml's libraries) | their authors |

The image keeps the SpiderFoot `LICENSE` file at `/home/spiderfoot/LICENSE`. The third-party services that SpiderFoot's modules query have their own terms; their API keys are the user's.

## Products of this repository

The Python SDK (`engines/python-sdk`) and the gRPC adapters (`modules/llm/engines/*/serve/grpc_adapter.py`) are part of this repository's own licence (see `LICENSE`).
