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

## Products of this repository

The Python SDK (`engines/python-sdk`) and the gRPC adapters (`modules/llm/engines/*/serve/grpc_adapter.py`) are part of this repository's own licence (see `LICENSE`).
