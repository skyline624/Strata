# Voice engine

The Studio runs the Python inference code from the former `resume_transcription` module behind the same Audio and Engine gRPC services. The scheduler assigns one CUDA GPU to the process.

| RPC | Implementation |
|---|---|
| `Transcribe` | Parakeet TDT 0.6B v3 via NeMo, Silero VAD and word timestamps |
| `Diarize` | pyannote Community-1 with an exact count or independent minimum and maximum |
| `EmbedVoice` | 256-value pyannote Community-1 centroid, compatible with the old registry |
| `Synthesize` | Qwen3-TTS 1.7B CustomVoice or Base via PyTorch, with progressive 24 kHz PCM output |
| `ListVoices` | Nine Qwen presets and the reference-voice capability |

The Studio image supplies separate NeMo and Qwen virtual environments. Qwen runs in a child process over a private Unix socket. The Brain owns API authentication, the voice registry and user data. Model files are pinned in `engine.yaml` and live under `SERVEURIA_MODELS_DIR`. An administrator installs or imports them from the Models page.

TalkTrack sends `numSpeakers` when its minimum and maximum are equal. It can otherwise send either or both of `minSpeakers` and `maxSpeakers` when uploading to `/api/audio/transcriptions`.

Parakeet detects the language from the audio. An explicit French request enables the legacy retry for windows whose result looks English.

Use `deploy/engines/build-artifact-voice.sh` to package the engine. The [legacy voiceprint import](../../../../docs/guide/voice-import.md) reuses consent already recorded in Studio.
