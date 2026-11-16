# Voice engine

C# engine for the Audio module. It runs as its own process and serves the `Audio` and `Engine` gRPC contracts on a
Unix socket (`protos/audio/v1/audio.proto`, `protos/engine/v1/engine.proto`, hosted by `ServeurIa.Engine.Sdk`).
The Brain never loads a model itself (ADR 0002).

| RPC | Model | Notes |
|---|---|---|
| `Transcribe` | Parakeet TDT 0.6b v3 int8 (ONNX Runtime) | 25 European languages, language detected by the model. Progress events, then the transcript with timed words |
| `Diarize` | pyannote-3.0 segmentation + 3D-Speaker ERes2Net (sherpa-onnx) | Turns and one embedding per speaker, labelled `SPEAKER_00`... by first appearance |
| `EmbedVoice` | 3D-Speaker ERes2Net (sherpa-onnx) | One vector per clip, with its `model_id` |
| `Synthesize` | Kokoro multi-lang v1.0 (sherpa-onnx); F5-TTS when `reference_audio` is set | PCM s16le, one chunk per sentence, the last one has `final = true` |
| `ListVoices` | | 53 Kokoro voices, plus one cloning entry (`f5-<language>`) per F5 export found |

## Input audio

`AudioInput.path` is decoded by `ffmpeg` (`VOICE_FFMPEG_PATH`, default `ffmpeg` on the `PATH`) to mono float at the rate the
model wants. `pcm_f32le` needs `sample_rate` (and `channels` when not mono); it is mixed down and resampled in process.
Long audio is cut into windows of at most 30 s, at the quietest 100 ms frame in their last 5 s, before the encoder sees it.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `SERVEURIA_MODELS_DIR` | none, required | Models volume. Each model sits in `<dir>/<model id>/` (ids in `engine.yaml`) |
| `VOICE_ONNX_PROVIDER` | `auto` | `cuda`, `cpu`, or `auto` (CUDA when it loads, else CPU). `cuda` fails at start if CUDA is unusable |
| `VOICE_NUM_THREADS` | min(8, cores) | CPU threads |
| `VOICE_CLUSTERING_THRESHOLD` | `0.95` | Diarization clustering (higher = fewer speakers). Calibrated on three recordings only, see `VoiceOptions.cs` |
| `VOICE_FFMPEG_PATH` | `ffmpeg` | |
| `VOICE_PARAKEET_DIR`, `VOICE_SPEAKER_EMBEDDING_MODEL`, `VOICE_SEGMENTATION_MODEL`, `VOICE_KOKORO_DIR`, `VOICE_F5_DIR_PREFIX` | see `VoiceOptions.cs` | Paths relative to the models dir |

Options reach the services through `IOptions<VoiceOptions>`; `VoiceOptions.FromEnvironment` is the only reader of the environment.

Fetch the models (checks every sha256 from `engine.yaml`, resumes by skipping what is already correct):

```
scripts/fetch-models.sh /path/to/models                 # everything, about 2.7 GB
scripts/fetch-models.sh /path/to/models kokoro-multi-lang-v1_0 parakeet-tdt-0.6b-v3-int8 ...   # a subset
```

## Windows note

espeak-ng (Kokoro phonemizer) opens its data files with the ANSI code page: a models path with accented characters
(`E:\Développement\...`) makes the native library abort the process ("Illegal byte sequence"). Use an ASCII path
(a junction is enough). Linux is not affected.

## Health: READY means loaded

The engine is `STARTING` while it loads Parakeet, the diarizer (segmentation + embedding) and Kokoro in the background,
then `READY`. If a model file is missing or does not load it is `FAILED` and the message names the files. While a request runs
it reports `BUSY`. F5-TTS is the exception: each export is ~1.5 GB and only voice cloning needs it, so it loads on the first
cloning request (at most two stay resident, the least recently used is released). `Describe` lists the loaded models;
the VRAM figures in `engine.yaml` are measured (see Linux and GPU), the per-model split in `Describe` is an estimate.

## Voice cloning (F5-TTS)

An export is a folder `<models>/f5-tts-<language>/` with `F5_Preprocess.onnx`, `F5_Transformer.onnx`, `F5_Decode.onnx` and
`vocab.txt`, as produced by [DakeQQ/F5-TTS-ONNX](https://github.com/DakeQQ/F5-TTS-ONNX). The engine drives that export's real
graph contract (preprocess, then one `F5_Transformer` call per flow-matching step, then decode). Only English is listed in
`engine.yaml` (`nibor1896/F5-TTS-English-ONNX`); it is CC-BY-NC-4.0, non-commercial. Other languages: drop another export in
`f5-tts-<language>`. A request clones when `reference_audio` (5 to 12 s, at most 20 s) and `reference_text` (its exact transcript)
are set; `language` picks the export (`en` when empty). `voice` and `speed` are ignored when cloning. The sample rate of the
result is 24 kHz.

## ONNX Runtime: one native library for two packages

`org.k2fsa.sherpa.onnx` (diarization, embeddings, Kokoro) and `Microsoft.ML.OnnxRuntime.Gpu` (Parakeet, F5) both ship
`runtimes/<rid>/native/libonnxruntime.so` (`onnxruntime.dll` on Windows), and the build copies only one of them. VoxMind hit
this: the managed 1.22 library was picked, sherpa's C API demands the `VERS_1.23.2` symbols, and the process crashed with
`DllNotFoundException`. It was patched by overwriting the library with sherpa's own after build and publish.

Here the cause is removed instead of patched: both are pinned to the same ONNX Runtime version, 1.23.2
(`OnnxRuntimeVersion` in `Directory.Packages.props`; sherpa-onnx 1.12.32 is built against it, so bump them together). Whichever
copy lands in the output then satisfies both. Microsoft's is the one that must win, because the CUDA execution provider
(`libonnxruntime_providers_cuda.so`) only exists next to it, so the `.csproj` copies Microsoft's natives over the output after
`Build` and `Publish`. sherpa-onnx is then given `provider = "cuda"` and uses that same library. This is why the conflict stays
in this process and never reaches the Brain.

The CUDA provider needs the CUDA 12 runtime and cuDNN 9 on the host. With `auto`, the engine probes
`AppendExecutionProvider_CUDA` once at start and falls back to CPU if it fails; the choice is logged and shown in the READY message.
Parakeet is the int8 export, so a good part of its graph runs on CPU even with CUDA.

## Linux and GPU

`scripts/gpu-smoke.sh [cpu] [cuda]` reproduces the validation on a Linux host with Docker and the NVIDIA runtime: it builds the
image `scripts/gpu-smoke.Dockerfile` (.NET 10 SDK, ffmpeg, CUDA 12.9 + cuDNN 9; also the reference runtime of the engine), publishes
`-r linux-x64`, checks that `libonnxruntime.so` carries the `VERS_1.23.2` symbols and that `libonnxruntime_providers_cuda.so` is next to it,
runs the `Category=Models` tests (which include `BenchTests`, the timings) once per provider, and samples `nvidia-smi` to fail when
the CUDA run never touches the GPU. It needs `SERVEURIA_MODELS_DIR` and `VOICE_TEST_AUDIO_DIR` (VoxMind `test_audio`).
`VOICE_BENCH_F5=0` skips the F5 part (70 s on CPU).

Measured on 2 x RTX 3090 (one used), AMD EPYC 7232P 8 cores / 16 threads, driver 615, CUDA 12.9, cuDNN 9:

* READY after 5 to 8 s with the models in the page cache (`startupTimeoutSeconds: 180` leaves room for a cold disk); 2.1 to 2.6 GiB of VRAM, about 6.3 GiB at peak with one F5 export loaded.
* Kokoro: first chunk 0.3 s on CUDA, 1.4 s on CPU. F5-TTS (3 s of speech): 10 to 12 s on CUDA, 60 to 65 s on CPU (one chunk, no streaming).
* Transcription (int8 Parakeet) runs at 0.07 to 0.1 x real time on both: the int8 graph runs mostly on CPU, CUDA brings nothing.
  A float export might gain; none is in `engine.yaml`, not tested.
* Diarization: ERes2Net sees a new input length for every segment and is twice as slow on CUDA (0.27 x real time) as on CPU (0.13, A/B on an idle host). The host is shared in practice: timings move by a factor of 2 with other CPU load.
  The speaker models (segmentation, embeddings) therefore always run on CPU, see `OnnxRuntimeSelector.SpeakerProvider`.
* The host needs `ffmpeg`, CUDA 12 and cuDNN 9 (`libcudnn.so.9`); `ldd libonnxruntime_providers_cuda.so | grep "not found"` names what is missing.

## Not carried over from VoxMind

Cohere, Coqui and Chatterbox engines, the Qwen3/vLLM sidecar, `SessionManager` and the SQLite profile store, the file bridge,
the one-model-at-a-time switch by file, the monolithic configuration object, the Silero VAD (audio is cut at quiet frames
instead) and the stopword language detector (`Transcript.language` echoes the request; the Brain detects it from text).
The F5 code was rewritten: VoxMind assumed a graph contract that the public exports do not have.
