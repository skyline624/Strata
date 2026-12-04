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

## Qwen4-35B-A3B (Unsloth Q8_0), `config/qwen4-35b-a3b-q8_0.json`

The kernels are compiled per model shape, so this model has its own build (the default `build/` stays Flash-Next):

```sh
GEOMETRY=q4_lite modules/llm/engines/strata/scripts/build.sh     # -> build-q4_lite/ (strata, strata-vision, CUDA libs)
```

The file has 41 blocks: 40 trunk layers plus one in-file MTP layer (`blk.40.*`, `nextn_predict_layers = 1`). Strata runs the
trunk only: the geometry reader, the dense loader and `iq_pack.py` skip every block from the trunk count on, so
`config/qwen4-35b-a3b-q8_0.json` has no `--mtp` (see the MTP drafter below).

Pack (from `terminal/`, once; the Q8_0 matrices stay in the GGUF, the pack holds the small float tensors and the tokenizer):

```sh
python3 tools/iq_pack.py --compat-bf16   --gguf {modelsDir}/qwen4-35b-a3b-q8_0/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf   --out {dataDir}/packs/qwen4-35b-a3b-q8_0
```

Expert profile (the engine refuses a profile of another shape; this one is neutral, 40 layers x 256 experts, nothing learned;
`--expert-profile-save` can replace it after a run):

```sh
python3 tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out {dataDir}/packs/qwen4-35b-a3b-q8_0/expert-profile.bin
```

Files: `{modelsDir}/qwen4-35b-a3b-q8_0/Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf` (shard 2 holds only
`per_layer_token_embd.weight`, passed as `--ple-gguf`) and `{modelsDir}/qwen4-35b-a3b-q8_0/mmproj-BF16.gguf`. Run it like the
smoke test below with `--config $PWD/../config/qwen4-35b-a3b-q8_0.json`. `--spec 4` runs with the prompt-lookup drafter (no draft layer).

MTP drafter, `config/qwen4-35b-a3b-q8_0.mtp.json` (the same plus `--mtp`, `--batch-mtp`, `--spec-min-p 0.5`). The rt directory comes
straight from the GGUF's `blk.40.*` (no checkpoint download); from `terminal/`, once, on the machine that holds the GGUF:

```sh
/mnt/donnees/serveur-ia-prod/engines/strata/0.1.72/.venv/bin/python tools/mtp_from_gguf.py --gguf {modelsDir}/qwen4-35b-a3b-q8_0/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --out {dataDir}/mtp/qwen4-35b-rt
python3 tools/mtp_from_gguf_test.py     # self-check of the tool (synthetic file)
```

It writes `dense.bin`, `dense.txt`, `experts.bin` (256 Q8_0 experts, ~0.8 GB of VRAM) and `experts.txt`; no `draft_vocab.bin`, so the
draft head runs over the whole vocabulary. The engine refuses an rt whose tensor shapes are not this build's.

## Sleep (standby)

When another engine needs the GPUs, the brain puts Strata to sleep instead of ending it (`supportsStandby: true`); the next
request wakes it in seconds instead of a full restart. The adapter opens the brain's standby socket (`<socket>.memory`,
`engine_memory.standby_socket`; the artifact build copies `engine_memory.py` into `terminal/`). `sleep`/`wake` call
`Service.sleep()`/`Service.wake()`, also reachable as `POST /v1/sleep` and `POST /v1/wake`; `GET /v1/status` has `sleeping`.

- Engine stdin protocol: `SLEEP` answers `SLEEP OK freed_mib=<a>,<b> host_mib=<n> ms=<t>` or `SLEEP ERR <reason>`; `WAKE`
  answers `WAKE OK ms=<t>` or `WAKE ERR <reason>`. Both are idempotent. While asleep, GEN/BGEN/VRAM answer an error containing `asleep`.
- Copied to host RAM at SLEEP and back at WAKE: non-expert weights (pack arenas, dense matrices, output head, MTP). Experts
  are not copied (their host source stays resident; the cache is refilled at WAKE). Dropped and zeroed at WAKE: KV, session,
  prefill scratch, MTP snapshots. Virtual addresses do not change (driver VMM unmap/remap), so CUDA graphs and pointers stay valid.
- The vision encoder (`strata-vision`) is ended at SLEEP and restarted in the background after WAKE.
- A generation request that arrives while asleep wakes the engine first. The idle unload skips a sleeping engine; `/v1/unload`
  still ends it.
- Failure: any error on sleep or wake makes the socket answer `ERROR`; the brain then ends the engine and starts a new one (the
  previous behaviour). A wake that fails ends the engine process itself.
- Measured 2026-12-03 (2x RTX 3090, ista-iq3_s, standalone server): awake 22545 / 22478 MiB per card (vision encoder included),
  asleep 906 / 1142 MiB; SLEEP 5.7-10 s (`host_mib` 8243, RSS +8.2 GiB); WAKE 3.6 s; a chat sent while asleep answers its
  first token in 5.4 s; decode unchanged after wake (71-84 tok/s on the same prompt, 73-78 with `STRATA_SLEEP=0`).
  Manifest: `standbyResidentVramMibPerGpu: 1280`, `standbyHostRamMib: 9216`.
- `STRATA_SLEEP=0` turns the VMM pool off (allocations are plain `cudaMalloc`, SLEEP refuses).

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
