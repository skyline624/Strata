# Strata in serveur-ia

Our notes; the upstream `README.md` is left untouched so subtree pulls stay clean. Engine manifest: `engine.yaml`.

## Build (once per version, about 20 min on 6 CPUs)

```sh
modules/llm/engines/strata/scripts/build.sh      # docker, image maya-drama-toolchain:cuda13, sm_86
```

Output in `build/` (ignored by git): `strata`, `strata-vision`, plus the CUDA 13 runtime
libraries (`libcublas*.so.13`, `libcudart.so.13`) that the host does not have. The config templates list `build/` in
`lib_dirs`, so no `LD_LIBRARY_PATH` is needed. Env: `CPUS`, `MEMORY`, `ARCH`, `PORTABLE` (default `ON`, the AVX2 baseline
of the released binary). The source includes the vendored engine dependencies.

## Python environment

```sh
cd modules/llm/engines/strata
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -e ../../../../engines/python-sdk
```

## Weights layout (`--models-dir`, `--data-dir`)

Read only, never copied (symlinks are fine):

```
{modelsDir}/qwen3.8-flash-next-iq3s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf
{modelsDir}/qwen3.8-flash-next-iq3s/mmproj-Qwen3.8-Flash-Next-BF16.gguf
{dataDir}/packs/ista-iq3_s/      (dense.bin, index.txt, native_experts.txt, tokenizer/ ...)
{dataDir}/mtp/rt/                (draft layer)
{dataDir}/logs/                  (must exist, writable)
```

## Run by hand (what the brain does) and smoke test

```sh
cd modules/llm/engines/strata/terminal
CUDA_VISIBLE_DEVICES=0,1 ../.venv/bin/python -m serve.grpc_adapter --socket /tmp/sia-strata.sock --engine-id strata \
  --profile normal --config $PWD/../config/ista-iq3_s.json --models-dir <modelsDir> --data-dir <dataDir>
../.venv/bin/python ../../tests/gpu_smoke.py --socket /tmp/sia-strata.sock --vision --shutdown
```

Game profile: `--config $PWD/../config/ista-iq3_s.game.json`.

## Historical measurements (engine 0.1.58, 2x RTX 3090, 2026-11-16)

The current 0.1.70 build has not yet been measured.

| | normal (ctx 262144, 4 slots) | game (ctx 65536, 2 slots, 6 GiB reserve) |
|---|---|---|
| Start to READY | 133-154 s (files in page cache) | 83 s |
| VRAM per card | 23.0 / 23.2 GB | 17.8 GB idle, 21.1 GB with the image encoder |
| Host RAM | 69 GB lost, process maps 94 GB | same |
| Generation | 58-98 tok/s | 63-80 tok/s |

Production reference (`bench/resultats-serie.md`): 62-68 tok/s on the series, 80-117 on real requests.

Settings that matter: the templates use the production flags (`--kv int8`, `--layer-split auto`, `--batch-mtp`,
`--prefill 512`, `"sampling": {"experimental_speed_projection": true}`). Without them the same build ran at 33 tok/s.
