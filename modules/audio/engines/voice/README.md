# Voice engine

C# engine for the Audio module. It runs as its own process and serves the `Audio` and `Engine` gRPC contracts on a
Unix socket (`protos/audio/v1/audio.proto`, `protos/engine/v1/engine.proto`, hosted by `ServeurIa.Engine.Sdk`).
The Brain never loads a model itself (ADR 0002).

| RPC | Model | Notes |
|---|---|---|
| `Transcribe` | Parakeet TDT 0.6b v3 int8 and Whisper large-v3-turbo int8 (ONNX Runtime) | An explicit French request uses Whisper in French transcription mode. Automatic detection uses Parakeet. Both return timed words |
| `Diarize` | pyannote-3.0 segmentation + 3D-Speaker ERes2Net (sherpa-onnx) | Turns and one embedding per speaker, labelled `SPEAKER_00`... by first appearance |
| `EmbedVoice` | 3D-Speaker ERes2Net (sherpa-onnx) | One vector per clip, with its `model_id` |
| `Synthesize` | Qwen3-TTS 1.7B CustomVoice or Base (ONNX Runtime) | PCM s16le, one chunk per sentence, the last one has `final = true` |
| `ListVoices` | | Nine Qwen voices and the `qwen3-clone` capability |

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
| `VOICE_FFMPEG_PATH` | `ffmpeg` | Decodes references and adjusts speaking speed |
| `VOICE_PYTHON_PATH` | `python` | Python interpreter for the isolated ONNX worker. The Docker image supplies it |
| `VOICE_PARAKEET_DIR`, `VOICE_SPEAKER_EMBEDDING_MODEL`, `VOICE_SEGMENTATION_MODEL` | see `VoiceOptions.cs` | Paths relative to the models dir |

Options reach the services through `IOptions<VoiceOptions>`; `VoiceOptions.FromEnvironment` is the only reader of the environment.

Fetch the models (checks every sha256 from `engine.yaml`, resumes by skipping what is already correct):

```
scripts/fetch-models.sh /path/to/models
```

Outside Docker, create a Python environment and install `ServeurIa.Engines.Voice/Tts/requirements.txt`. Set `VOICE_PYTHON_PATH` to the environment's interpreter. The model registry pins the ONNX exports and their tokenizer files separately. The first CUDA load writes derived graphs with FP32 normalization next to the original weights; the models directory must be writable for that load.

## Speech and reference voices

The engine warms up Parakeet, segmentation and embeddings before reporting READY. The first speech request starts a Qwen3-TTS worker on the engine's assigned device. Switching between CustomVoice and Base replaces the warm worker to release its memory.

A request with reference audio and its exact transcript uses Base. French and English work with the same model and reference voices keep their saved IDs. A reference clip can be up to 20 seconds. Preset requests use CustomVoice. Legacy Kokoro voice IDs use the Qwen default and the original language when the request leaves `language` empty. The resulting timbre changes.

The API returns signed 16-bit PCM or WAV at 24 kHz. PCM starts when the first sentence has been generated. The worker uses the pinned [onnx-community Qwen3-TTS runtime](https://huggingface.co/onnx-community/Qwen3-TTS-12Hz-1.7B-Base/blob/16ec6f3335d919e0e007d825a6f47fdd2cd77594/inference.py), with ONNX Runtime handling model inference.

## ONNX Runtime: one native library for two packages

`org.k2fsa.sherpa.onnx` (diarization and embeddings) and `Microsoft.ML.OnnxRuntime.Gpu` (Parakeet) both ship
`runtimes/<rid>/native/libonnxruntime.so` (`onnxruntime.dll` on Windows), and the build copies only one of them. VoxMind hit
this: the managed 1.22 library was picked, sherpa's C API demands the `VERS_1.23.2` symbols, and the process crashed with
`DllNotFoundException`. It was patched by overwriting the library with sherpa's own after build and publish.

Here the cause is removed instead of patched: both are pinned to the same ONNX Runtime version, 1.23.2
(`OnnxRuntimeVersion` in `Directory.Packages.props`; sherpa-onnx 1.12.32 is built against it, so bump them together). Whichever
copy lands in the output then satisfies both. Microsoft's is the one that must win, because the CUDA execution provider
(`libonnxruntime_providers_cuda.so`) only exists next to it, so the `.csproj` copies Microsoft's natives over the output after
`Build` and `Publish`. sherpa-onnx uses that same library. This is why the conflict stays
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
`VOICE_BENCH_CLONE=0` skips the reference-voice benchmark.

Measured on 2 x RTX 3090 (one used), AMD EPYC 7232P 8 cores / 16 threads, driver 615, CUDA 12.9, cuDNN 9:

* Transcription (int8 Parakeet) runs at 0.07 to 0.1 x real time on both: the int8 graph runs mostly on CPU, CUDA brings nothing.
  A float export might gain; none is in `engine.yaml`, not tested.
* Diarization: ERes2Net sees a new input length for every segment and is twice as slow on CUDA (0.27 x real time) as on CPU (0.13, A/B on an idle host). The host is shared in practice: timings move by a factor of 2 with other CPU load.
  The speaker models (segmentation, embeddings) therefore always run on CPU, see `OnnxRuntimeSelector.SpeakerProvider`.
* The host needs `ffmpeg`, CUDA 12 and cuDNN 9 (`libcudnn.so.9`); `ldd libonnxruntime_providers_cuda.so | grep "not found"` names what is missing.

## Not carried over from VoxMind

Cohere, Coqui and Chatterbox engines, the Qwen3/vLLM sidecar, `SessionManager` and the SQLite profile store, the file bridge,
the one-model-at-a-time switch by file, the monolithic configuration object, the Silero VAD (audio is cut at quiet frames
instead) and the stopword language detector (`Transcript.language` echoes the request; the Brain detects it from text).
