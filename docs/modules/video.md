# Video module — spec (first release: video + montage). Formerly "Studio".

Next batches, decided 2026-11-16, in this order: playlists, music (YuE2), "écoute" analysis.
Detailed analysis: see the section "Next batches" at the end of this file.

Source of inspiration: `skyline624/studio-sequences` (Python), local clone `../studio-sequences`.
Decisions (product owner, 2026-11-16):

- First release = video (MiniMax H3, LTX-2.5) + library + montage. Image, music, 3D, Blender mock-up,
  LoRA workshop and "écoute" come later, in successive batches.
- LTX manifest references the official `Lightricks/LTX-2.5` DiT. On the owner's server the
  "Stubelius" remix DiT is imported from disk (no copy) as an alternative model through `/api/models/import`.
- Old data: only the 3 trained LoRA (`zq7vex-h3-1000/2000/3000`) are imported. The library starts empty.
  `/mnt/donnees/studio` stays untouched.
- The UI is redesigned (more intuitive and better looking), in the console's visual language. It is not a copy
  of the old pages. A mock-up is approved by the owner before pages are coded.
- Existing product rules apply: brain = sole GPU arbiter, priorities without preemption, accounts with
  per-account personal data, code in English, UI FR+EN, weights never shipped.

## Engines (`modules/studio/engines/video/`)

One Python package `serveur_ia_studio_video` (uses the shared SDK `engines/python-sdk`), two manifests:

| id | gpus | vramMibPerGpu | hostRamMib | maxConcurrency | models |
|---|---|---|---|---|---|
| `studio-video-h3` | min 2 max 2 | 22000 | 40000 | 1 | `minimax-h3` (DiT fl2va + ref2va int8, Qwen3-VL-32B int8 text encoder, video/audio VAE, processor), `minimax-h3-turbo` LoRA |
| `studio-video-ltx` | min 1 max 2 | 22000 | 40000 | 1 | `ltx-2.5` (official DiT int8 or the repackage, Gemma text encoder int8, VAEs, x2 upscaler) |

- Port the generation code from `studio-sequences/src/sequences/infrastructure/{h3_diffsynth,h3_multi_gpu,h3_tensoriel,ltx_diffsynth,ltx_multi_gpu,chargement_direct,loras,lora_en_place}.py`
  and what they import. Drop the old queue, workers, memory manager and placement simulator
  (`memoire.py`, `repartition.py`, `lanceur_workers.py`, `worker.py`, `lots.py`, `sqlite.py`): the brain does this.
- Model files and sha256 come from `studio-sequences/src/sequences/modeles/*.toml` (pinned revisions).
  Engines read paths from `SERVEURIA_MODELS_JSON`.
- The engine loads its models at start (state STARTING then READY), keeps them while alive, and serves
  `Video.Generate` one call at a time. Progress events at least per denoising step and per stage
  (encode, denoise, decode, mux). Cancel = cooperative stop between steps.
- Pinned venv: torch/diffsynth/sageattention versions of `studio-sequences/pyproject.toml` (torch 2.13 cu130,
  diffsynth 2.1.8). One `requirements.txt` shared by both engines. Runtime kind `python-venv`.
- Licences in manifests: MiniMax H3 Community License, LTX-2 Community License (accept-licence flow).

## Contract

`protos/studio/v1/studio.proto` — service `Video` (`Generate` streaming `VideoEvent`, `ListModels`).

## Brain module (`modules/studio/ServeurIa.Modules.Studio`)

Same shape as the Audio module (IBrainModule, EF contributor, own migration, scope `studio`).

- Entities (all `IAccountOwned`):
  - `StudioMedia(Id, AccountId, Sha256, Kind video|image|audio, MimeType, Bytes, Width?, Height?, DurationSeconds?, OriginalName?, CreatedAt)`
    — content-addressed files under `{DataDir}/media/studio/<sha256[0..2]>/<sha256>.<ext>`, deduplicated per account,
    import ≤ 2 GiB. Thumbnail (first frame JPEG) generated with ffmpeg.
  - `Sequence(Id, AccountId, EngineId, ModelId, Mode, ParamsJson, State, TaskId, MediaId?, ParentSequenceId?, Seed?, CreatedAt, EndedAt?, Error?)`.
  - `Lora(Id, AccountId, Name, BaseModel, Path, Bytes, Sha256, CardJson, CreatedAt)` — import from a local path (no copy) or upload.
  - `Montage(Id, AccountId, Name, ItemsJson [sequence/media ids + transition cut|fade + duration], MusicMediaId?, Profile 720p|1080p, State, TaskId, MediaId?, CreatedAt)`.
- Generation: `POST /api/studio/sequences` -> TaskRecord (Batch priority) -> `IScheduler.AcquireAsync` for the
  engine of the chosen model -> `Video.Generate` with paths in the shared data dir -> result file hashed into
  `StudioMedia`. Progress through the existing task SSE. Cancel = cancel the task.
- Continuation: `POST /api/studio/sequences/{id}/continue` (mode CONTINUATION, `continue_from_path` = parent media).
- Contact sheet: `GET /api/studio/media/{id}/sheet` (numbered frames grid, ffmpeg, cached).
- Montage: CPU only, no lease. ffmpeg child process (cut / xfade + acrossfade, optional music track mixed,
  720p or 1080p H.264/AAC). Runs as a task.
- Prompt helper: port `studio-sequences/src/sequences/redaction/ref2va.py` (deterministic, no LLM) to C#:
  `POST /api/studio/prompt/ref2va` returns the composed prompt from structured fields.
- Media streaming: `GET /api/studio/media/{id}` with HTTP Range; `GET /api/studio/media/{id}/thumbnail`.
- Endpoints list: sequences (create, list with filters, get, delete, continue), media (upload, list, get, thumbnail,
  sheet, delete when unused), loras (list, import, delete), montages (create, get, list, delete), models
  (`GET /api/studio/models` from manifests + engine `ListModels` when running), prompt helper.
- MCP tools (scope `mcp` + `studio`): `studio_generate_video`, `studio_list_sequences`, `studio_create_montage`.

## Web (`web/src/modules/studio/`)

Three spaces, redesigned: **Créer** (video form by model, presets, references with roles, LoRA picker,
seed, prompt helper, live progress), **Bibliothèque** (grid of results and imports, detail panel, reuse
parameters, continue, contact sheet, delete), **Montage** (timeline with drag and drop, transitions, music,
profile, render). Drafts autosaved in localStorage. FR+EN strings.

## Data import on the owner's server

- LoRA: register `/mnt/donnees/studio/modeles/...zq7vex-h3-{1000,2000,3000}...` for the admin account (path, no copy).
- Stubelius DiT: `/api/models/import` as alternative model of `studio-video-ltx`.

## Tests

- FakeEngine implements `Video` (writes a tiny generated MP4 with ffmpeg or a fixed fixture, progress events, honours cancel).
- Brain: generation through the real scheduler, cancel frees the lease, continuation, montage with ffmpeg on
  fixtures, Range streaming, account isolation, ref2va helper parity with Python on sample inputs.
- Python engine: unit tests of request mapping and frame-grid rounding without GPU.
- Server: real H3 run (short, low resolution) and real LTX run on the 2× RTX 3090, then deploy.

## Next batches (decided 2026-11-16)

Source analysis: `studio-sequences` (`moteurs/yue2.py`, `moteurs/ecoute_etape.py`, `domaine/ecoute.py`,
`redaction/suno.py`) and `serveur-gestion/interface/src/studio/` (Playlists, Publication, Ecoute pages: the real
playlist product lived there, its state was a browser draft).

### Batch A — playlists (brain only, no GPU)

Product: rebuild the playlist of a YouTube video with Suno takes. Import a folder of tracks, pick the retained
take per track, assemble, then publish (background image/video imported, thumbnail, description, video).
- State on the server (entities `Playlist`, `PlaylistTrack`), no browser draft.
- Assembly ≤ 60 tracks, mp3 320k or wav, `acrossfade` qsin, chapters `MM:SS` (start = previous end − fade).
- Video 1080p30: loop encoded once (x264 crf 18, `-bf 0`) then repeated with `-c:v copy`, AAC 320k; loop modes
  xfade / ping-pong / plain.
- Thumbnail 1280×720 with SkiaSharp and the Audiowide font (OFL, shipped).
- Titles, scene prompt and description hook drafted by the local LLM through `ILlmClient`.
  `ILlmClient` gains temperature, JSON mode, reasoning off and stop sequences.
- The background is imported in this batch; "generate the background" comes with the Image/LTX batches.

### Batch B — music (YuE2)

Engine `studio-music` (Python, same venv as the video engines: torch 2.13 cu130, diffsynth 2.1.8), 1 GPU, ~14 GiB.
Song task (lyrics with section tags, style tags, optional ABC score, CoT full|melody|off, steps 4–100,
cfg 1–3, seed) and ABC-only task; WAV 48 kHz stereo 16 bit; 4 progress phases. YuE2 is CC BY-NC 4.0:
default manifest, behind licence acceptance, with a "non-commercial use" banner in the UI.

### Batch C — "écoute" analysis

- C1: faithful port of the current Python pipeline in one gRPC engine `studio-listen` (venv torch 2.8 cu128,
  as today). The analysis sheet logic (`domaine/ecoute.py`) and the Suno logic (`redaction/suno.py`, draft /
  validate / compare takes with the 0–100 score / correct, list of ~160 artists) are rewritten in C# in the brain,
  with parity tests against the 171 analyses and the 28 Suno proposals + 2 takes of the old server (test cases only;
  old library not imported).
- C2: replace pipeline steps one by one by a C# ONNX engine (RoFormer, HT-Demucs, All-In-One, CREPE,
  Discogs-EffNet heads, CLAP), checking numeric parity on the golden set.
- Lyrics: existing `voice` engine (Parakeet, word timestamps) on the separated vocals.
- Description: Music Flamingo if installed, else ACE-Step captioner, else none. Analysis profiles
  quick / full / full + description instead of technical checkboxes.
- madmom and Essentia models (CC BY-NC-SA) are optional packs; Essentia code (AGPL) is not linked: key DSP
  reimplemented in C#. Without the packs the sheet degrades cleanly.
- Stems kept: vocals and accompaniment; the others only with "keep separated tracks". Stem extraction is also
  offered as a standalone feature.
- Suno lyrics: the user writes, pastes, or generates locally (Strata/Maya) with automatic validation loop;
  Claude through MCP stays possible. Product rule: analysis only, the reference audio is never sent to a third party.
- Suno vocabulary in English (what Suno reads); UI labels FR + EN.

## Split decided 2026-11-16: Video and Image modules

There is no "Studio" module: the console has two modules, **Vidéo** and **Image**.
- Video: scope `video`, routes `/api/video/*`, engines `video-h3`, `video-ltx`, folder `modules/video/`,
  proto `protos/video/v1/video.proto`.
- Image: scope `image`, routes `/api/image/*`, engine `image-qwen` (Qwen-Image 2.1 via DiffSynth, same Python venv
  as the video engines, 1–2 GPUs), folder `modules/image/`, proto `protos/image/v1/image.proto`. Features from the old
  studio: text-to-image, references (edit / subject / style), image-to-image strength, batch of N images (seed + i),
  LoRA. Qwen Research License (non-commercial): behind licence acceptance with a banner. The NoctQ V4 DiT
  (CivitAI, converted locally) is imported on the owner's server as an alternative model; the manifest references
  the official Qwen DiT.
- Shared: content-addressed media library (`IMediaStore` in Core, `/api/media/*`), LoRA store, the redesigned UI
  language of the approved mock-up (Créer / Bibliothèque, plus Montage for video).
- Music, playlists and "écoute" batches below stay as planned (their module names will be decided with them).
