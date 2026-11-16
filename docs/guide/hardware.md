# Hardware requirements

The figures come from the engine manifests (`modules/**/engine.yaml`, `requirements`), which the console shows next to
each module and the scheduler enforces. Where a number was measured it says so. The test machine is 2 x RTX 3090 (24 GB),
128 GB of RAM, 16 cores, driver 615.

| Module / engine | Cards | VRAM per card | Host RAM | Notes |
|---|---|---|---|---|
| **LLM, Strata** (Qwen3.8-Flash-Next, IQ3_S) | exactly 2, compute capability 8.6+ (the shipped config splits the model over two cards; one card was never run) | about 23.2 GB (measured, normal profile) | **72 GB** (measured: 69 GB lost, the process maps 94 GB) | Default LLM engine. 83 GB of weights on disk (+ 3 GB packs). Start to ready 83-154 s with the files in the page cache |
| **LLM, Maya** (GLM-5.3-Flash, Maya-S24 IQ2_XXS_S) | exactly 2 | about 22.9 GB (measured) | **64 GB** (measured: 61 GB lost) | Needs both cards. Start to ready 126-131 s |
| **Audio, voice** (Parakeet, diarization, Kokoro, F5-TTS) | 0 or 1 | 2.1-2.6 GiB at ready, 6.3 GiB peak with F5-TTS loaded (measured); the manifest reserves 8 GiB | 8 GiB | Runs on CPU without a card. CUDA 12 and cuDNN 9 are in the image. Ready in 5-8 s. About 2.7 GB of models |

Strata's "game" profile trades context for VRAM: about 17.8 GB per card idle (21.1 GB with an image) and a 65 536 token
context. Maya's game profile uses about 18.3 GB per card.

## Reading the table

- **LLM and voice together.** The brain is the only arbiter of the cards (ADR 0001): it stops an idle engine to start
  another and never preempts a running request. Strata and Maya take both cards. Voice asks for no card at minimum, so it
  starts next to them and runs on the CPU (transcription and diarization are CPU-bound anyway; F5-TTS cloning is about six
  times slower than on a card). The two LLM engines exclude each other: starting one stops the other when it is idle.
- **Idle engines are unloaded.** An engine with no running request for 15 minutes is stopped to free the cards (the next
  request starts it again and waits for it). Change the delay in Administration, Profiles (0 keeps engines loaded until
  their room is needed); an engine manifest can set its own with `requirements.idleTimeoutSeconds`. An administrator can
  also unload an idle engine from the dashboard, or with the `stop_engine` MCP tool; an engine in use is never stopped.
- **RAM is the limit on most machines.** The LLM engines map their weights and lock part of them in memory. The
  container is started with `ipc: host` and `memlock: unlimited` for that. If the host (or WSL) has less than the figure,
  the wizard warns and the engine will not start.
- **Disk.** Models go to `models/`, engines to `engines/` (Strata artifact 0.5 GB, voice 0.25 GB, plus the Python
  environment), the database and media to `data/`. Plan 100 GB for Strata with the voice models, 150 GB with Maya too.
- **Windows (WSL2).** WSL gets half of the machine's RAM unless `.wslconfig` says otherwise (`deploy/install-wsl.ps1
  -SetWslMemory`). GPUs are shared with Windows: leave a few GB to the desktop.
- **Other architectures.** The LLM binaries of the release are `sm_86`. The voice engine uses ONNX Runtime CUDA and runs on
  any card the CUDA 12.9 runtime supports.

## Measured with this build

| | Result |
|---|---|
| Strata, normal profile (ctx 262 144, 4 slots) | 58-98 tok/s generation, ready in 133-154 s |
| Strata, game profile | 63-80 tok/s, ready in 83 s |
| Voice, Kokoro | first chunk 0.3 s on CUDA, 1.4 s on CPU |
| Voice, transcription (int8 Parakeet) | 0.07-0.1 x real time |
| Voice, F5-TTS (3 s of speech) | 10-12 s on CUDA, 60-65 s on CPU |
