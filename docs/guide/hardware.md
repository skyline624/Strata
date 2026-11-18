# Hardware requirements

The figures come from the engine manifests (`modules/**/engine.yaml`, `requirements`), which the console shows next to
each module and the scheduler enforces. Where a number was measured it says so. The test machine is 2 x RTX 3090 (24 GB),
128 GB of RAM, 16 cores, driver 615.

| Module / engine | Cards | VRAM per card | Host RAM | Notes |
|---|---|---|---|---|
| **LLM, Strata** (Qwen3.8-Flash-Next, IQ3_S) | exactly 2, compute capability 8.6+ (the shipped config splits the model over two cards; one card was never run) | about 23.2 GB (measured, normal profile) | **72 GB** (measured: 69 GB lost, the process maps 94 GB) | Default LLM engine. 83 GB of weights on disk (+ 3 GB packs). Start to ready 83-154 s with the files in the page cache |
| **LLM, Maya** (GLM-5.3-Flash, Maya-S24 IQ2_XXS_S) | exactly 2 | about 22.9 GB (measured) | **64 GB** (measured: 61 GB lost) | Needs both cards. Start to ready 126-131 s |
| **Audio, voice** (Parakeet NeMo, pyannote, Qwen3-TTS PyTorch) | 1, compute capability 8.0+ | The manifest reserves 18,000 MiB | 12 GiB | About 16 GB of model weights |

Strata's "game" profile trades context for VRAM: about 17.8 GB per card idle (21.1 GB with an image) and a 65 536 token
context. Maya's game profile uses about 18.3 GB per card.

## Reading the table

- **LLM and voice together.** The brain is the only arbiter of the cards (ADR 0001): it stops an idle engine to start
  another and never preempts a running request. Strata and Maya take both cards. Voice waits until the scheduler can assign a card.
- **Idle engines are unloaded.** An engine with no running request for 15 minutes is stopped to free the cards (the next
  request starts it again and waits for it). Change the delay in Administration, Profiles (0 keeps engines loaded until
  their room is needed); an engine manifest can set its own with `requirements.idleTimeoutSeconds`. An administrator can
  also unload an idle engine from the dashboard, or with the `stop_engine` MCP tool; an engine in use is never stopped.
- **RAM is the limit on most machines.** The LLM engines map their weights and lock part of them in memory. The
  container is started with `ipc: host` and `memlock: unlimited` for that. If the host (or WSL) has less than the figure,
  the wizard warns and the engine will not start.
- **Disk.** Models go to `models/`, engines to `engines/`, and the database and media go to `data/`. The Studio image supplies the two voice virtual environments.
- **Windows (WSL2).** WSL gets half of the machine's RAM unless `.wslconfig` says otherwise (`deploy/install-wsl.ps1
  -SetWslMemory`). GPUs are shared with Windows: leave a few GB to the desktop.
- **Other architectures.** The LLM binaries of the release are `sm_86`. Voice uses the CUDA 12.8 PyTorch runtime.

## Measured with this build

| | Result |
|---|---|
| Strata, normal profile (ctx 262 144, 4 slots) | 58-98 tok/s generation, ready in 133-154 s |
| Strata, game profile | 63-80 tok/s, ready in 83 s |
