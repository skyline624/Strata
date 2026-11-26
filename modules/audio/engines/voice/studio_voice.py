"""Studio gRPC entry point for the former serveur-ia Python audio engine."""

import asyncio
import io
import logging
import os
import queue
import socket
import subprocess
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path

import grpc
import numpy as np

from serveur_ia_engine.proto.audio.v1 import audio_pb2 as pb
from serveur_ia_engine.proto.audio.v1 import audio_pb2_grpc as rpc
from serveur_ia_engine.server import StateTracker, parse_args, serve
from transcription_server.alignment import group_into_turns
from transcription_server.asr.nemo_parakeet import load_nemo_engine
from transcription_server.audio import AudioDecodeError, SAMPLE_RATE, decode_to_pcm
from transcription_server.diarization.pyannote_engine import load_pyannote_engine
from transcription_server.pipeline import TranscriptionRequest, _transcrire, run_pipeline
from transcription_server.runtime import empty_cache
from transcription_server.tts.audio_output import _atempo_filters
from transcription_server.tts.client import UnixTtsClient
from transcription_server.tts.domain import CUSTOM_VOICE_SPEAKERS, SynthesisRequest, TtsMode
from transcription_server.tts.reference import InvalidReferenceError, ReferenceLimits, prepare_reference
from transcription_server.tts.text import TextSegment, segment_text
from transcription_server.vad.silero import load_silero_vad_engine

LOG = logging.getLogger(__name__)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
TTS_RATE = 24000
LANGUAGES = dict(zip(
    "en fr de it es pt ru zh ja ko".split(),
    "English French German Italian Spanish Portuguese Russian Chinese Japanese Korean".split(),
    strict=True,
))
VOICES = {speaker.lower(): speaker for speaker in CUSTOM_VOICE_SPEAKERS}
LEGACY_LANGUAGES = dict(zip("abefhijpz", ("en", "en", "es", "fr", "auto", "it", "ja", "pt", "zh"), strict=True))
QWEN_MODES = {
    "TTS_CUSTOM_VOICE_MODEL": "qwen3-tts-1.7b-customvoice",
    "TTS_CLONE_MODEL": "qwen3-tts-1.7b-base",
    "TTS_VOICE_DESIGN_MODEL": "qwen3-tts-1.7b-voicedesign",
}


SEGMENT_CHARS = 700  # ~47 s de francais : large marge sous les 2048 jetons (codec 12 Hz) du modele
VOICE_SAMPLE_CHARS = 100  # VoiceDesign : amorce d'au moins 100 car. dont l'audio fixe la voix des parties suivantes
VOICE_SAMPLE_MAX_CHARS = 200  # limite d'une phrase de l'amorce, pour rester sous les 30 s de reference


class Cancelled(Exception):
    pass


def plan_parts(text, designed):
    """Parties de ~700 car. ; en VoiceDesign, une amorce courte est rendue d'abord et sert de reference."""
    if not designed:
        return segment_text(text, SEGMENT_CHARS)
    sentences = segment_text(text, VOICE_SAMPLE_MAX_CHARS)
    head = []
    while sentences and sum(len(part.text) for part in head) < VOICE_SAMPLE_CHARS:
        head.append(sentences.pop(0))
    parts = [TextSegment(" ".join(part.text for part in head), head[-1].pause_after_ms)]
    if sentences:
        parts += segment_text(" ".join(part.text for part in sentences), SEGMENT_CHARS)
    return parts


def design_reference(pcm, directory, vad):
    """Ecrit l'amorce VoiceDesign (PCM s16le 24 kHz) et la normalise comme une reference de clonage."""
    source = Path(directory) / "design.wav"
    with wave.open(str(source), "wb") as handle:
        handle.setparams((1, 2, TTS_RATE, 0, "NONE", ""))
        handle.writeframes(pcm)
    return prepare_reference(source, Path(directory), vad, ReferenceLimits(3, 30, -60, 0.01)).path


def check_active(context):
    if not context.is_active():
        raise Cancelled()


@contextmanager
def request_guard(context):
    try:
        yield
    except Cancelled:
        return
    except (ValueError, AudioDecodeError) as exc:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    except Exception:
        LOG.exception("Audio inference failed")
        context.abort(grpc.StatusCode.INTERNAL, "Audio inference failed. See engine logs.")


def decode(source, context):
    check_active(context)
    kind = source.WhichOneof("source")
    if kind == "path" and Path(source.path).is_file():
        return decode_to_pcm(source.path)
    if kind == "pcm_f32le":
        channels = source.channels or 1
        if not 1 <= channels <= 32 or not 1 <= source.sample_rate <= 384000:
            raise ValueError("Invalid PCM sample rate or channel count.")
        if len(source.pcm_f32le) % (4 * channels):
            raise ValueError("Incomplete PCM frame.")
        samples = np.frombuffer(source.pcm_f32le, dtype="<f4").reshape(-1, channels).mean(axis=1)
        if not np.isfinite(samples).all():
            raise ValueError("PCM contains non-finite samples.")
        if source.sample_rate != SAMPLE_RATE and samples.size:
            data = subprocess.check_output(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(source.sample_rate),
                 "-ac", "1", "-i", "pipe:0", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1"],
                input=samples.tobytes(),
            )
            samples = np.frombuffer(data, dtype="<f4").copy()
        return samples
    raise ValueError("An existing audio file or float PCM is required.")


def counts(request):
    exact, lower, upper = (getattr(request, name) if request.HasField(name) else None
                           for name in ("num_speakers", "min_speakers", "max_speakers"))
    if (0 in (exact, lower, upper) or (exact is not None and (lower is not None or upper is not None))
            or (lower is not None and upper is not None and lower > upper)):
        raise ValueError("Use a positive exact speaker count or ordered bounds.")
    return exact, lower, upper


def synthesis_settings(request):
    speaker = request.voice.lower()
    clone = request.HasField("reference_audio")
    legacy_language = LEGACY_LANGUAGES.get(speaker[0]) if len(speaker) > 3 and speaker[1:3] in {"f_", "m_"} else None
    language = (request.language or legacy_language or "auto").lower()
    language = LANGUAGES.get(language.split("-")[0], language.title())
    if language != "Auto" and language not in LANGUAGES.values():
        raise ValueError("Unsupported Qwen3-TTS language.")
    voice = None if clone else VOICES.get(speaker or "vivian")
    design = speaker == "qwen3-voice-design"
    if (design and (not request.instructions.strip() or clone)
            or not design and request.instructions or len(request.instructions) > 2000):
        raise ValueError("VoiceDesign requires a description and cannot accept reference audio.")
    if not clone and not design and voice is None:
        if legacy_language is None:
            raise ValueError("Unknown Qwen3-TTS voice.")
        voice = VOICES["vivian"]
    speed, rate = request.speed or 1.0, request.sample_rate or TTS_RATE
    if not 0.25 <= speed <= 4 or not 8000 <= rate <= 48000:
        raise ValueError("Invalid synthesis speed or sample rate.")
    if not request.text.strip() or len(request.text) > 4096:
        raise ValueError("Synthesis text must contain 1 to 4096 characters.")
    if clone and (not request.reference_text.strip() or len(request.reference_text) > 4096):
        raise ValueError("Cloning requires the reference transcript.")
    return clone, voice, language, speed, rate


def inference(work, context, event, stage):
    """Run blocking inference while gRPC publishes progress and observes cancellation."""
    updates = queue.SimpleQueue()

    def publish(done, total):
        check_active(context)
        updates.put((done, total))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(work, publish)
        while not pending.done() or not updates.empty():
            check_active(context)
            try:
                done, total = updates.get(timeout=0.2)
            except queue.Empty:
                continue
            yield event(progress=pb.Progress(done=done, total=total, stage=stage))
        return pending.result()


class VoiceEngine(rpc.AudioServicer):
    def __init__(self, models, state, runtime):
        self.models = models
        self.state = state
        self.runtime = runtime
        self.lock = threading.Lock()
        self.worker = None

    @cached_property
    def asr(self):
        return load_nemo_engine(
            str(self.models / "parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3.nemo"),
            "cuda", "float16",
        )

    @cached_property
    def vad(self):
        # 30 s : Parakeet perd la moitie de sa precision en fenetres de 5 s (WER fr 13,8 -> 7,2 %).
        return load_silero_vad_engine(max_segment_s=30.0)

    @cached_property
    def diarizer(self):
        return load_pyannote_engine(
            DIARIZATION_MODEL, None, "cuda", str(self.models / "pyannote-community-1/config.yaml")
        )

    @contextmanager
    def busy(self):
        with self.lock:
            self.state.set_busy()
            try:
                yield
            finally:
                self.state.set_ready()

    def Transcribe(self, request, context):
        with request_guard(context), self.busy():
            yield pb.TranscribeEvent(progress=pb.Progress(total=1, stage="decode"))
            if request.split_channels:
                if request.audio.WhichOneof("source") != "path":
                    raise ValueError("Channel separation requires an audio file.")
                diarize = request.HasField("channel_diarization")
                exact, lower, upper = counts(request.channel_diarization)
                settings = TranscriptionRequest(request.language or None, diarize, exact, lower, upper, "split", True)

                def split(progress):
                    import torch
                    try:
                        with torch.inference_mode():
                            return run_pipeline(request.audio.path, self.asr, self.diarizer if diarize else None,
                                                settings, 480, 15, 1.0, vad=self.vad, progress=progress)
                    finally:
                        for name in ("asr", "diarizer"):
                            if name in self.__dict__:
                                getattr(self, name).release_gpu()
                        empty_cache()

                result = yield from inference(split, context, pb.TranscribeEvent, "transcribe")
                yield pb.TranscribeEvent(result=pb.Transcript(
                    text=result.text, language=request.language, duration_seconds=result.duration, channels_aligned=True,
                    segments=[pb.Segment(text=t.text, start=t.start, end=t.end, speaker=t.speaker or "",
                                         words=[pb.Word(text=w.text, start=w.start, end=w.end) for w in t.words])
                              for t in result.turns],
                    channel_speakers=[pb.SpeakerEmbedding(speaker=name, model_id=e["model"], vector=e["vector"],
                                                          speech_seconds=e["speech_s"])
                                      for name, e in (result.speaker_embeddings or {}).items() if e["vector"]],
                ))
                return
            pcm = decode(request.audio, context)

            def transcribe(progress):
                try:
                    return _transcrire(pcm, self.asr, request.language or None, 480, 15, self.vad, progress=progress)
                finally:
                    if "asr" in self.__dict__:
                        self.asr.release_gpu()
                    empty_cache()

            words = yield from inference(transcribe, context, pb.TranscribeEvent, "transcribe")
            turns = group_into_turns(words, [], 1.0)
            yield pb.TranscribeEvent(result=pb.Transcript(
                text=" ".join(turn.text for turn in turns),
                language=request.language,
                duration_seconds=len(pcm) / SAMPLE_RATE,
                segments=[pb.Segment(text=turn.text, start=turn.start, end=turn.end) for turn in turns],
                words=[pb.Word(text=word.text, start=word.start, end=word.end) for word in words]
                if request.word_timestamps else [],
            ))

    def run_diarization(self, pcm, speaker_counts, hook=None):
        import torch

        try:
            with torch.inference_mode():
                return self.diarizer.diarize(pcm, *speaker_counts, hook=hook)
        finally:
            if "diarizer" in self.__dict__:
                self.diarizer.release_gpu()
            empty_cache()

    def Diarize(self, request, context):
        with request_guard(context), self.busy():
            speaker_counts = counts(request)
            yield pb.DiarizeEvent(progress=pb.Progress(total=1, stage="decode"))
            pcm = decode(request.audio, context)

            def diarize(progress):
                last = -1
                def hook(stage, artifact, *, total=None, completed=None, **kwargs):
                    nonlocal last
                    check_active(context)
                    if not total or completed is None or stage not in ("segmentation", "embeddings"):
                        return
                    done = (40 if stage == "embeddings" else 0) + int(completed * 40 / total)
                    if done > last:
                        last = done
                        progress(done, 100)
                return self.run_diarization(pcm, speaker_counts, hook)

            segments = yield from inference(diarize, context, pb.DiarizeEvent, "diarize")
            yield pb.DiarizeEvent(result=pb.Diarization(
                turns=[pb.SpeakerTurn(speaker=s.speaker, start=s.start, end=s.end) for s in segments],
                speakers=[
                    pb.SpeakerEmbedding(speaker=label, model_id=e.model, vector=e.values, speech_seconds=e.speech_s)
                    for label, e in getattr(segments, "embeddings", {}).items()
                    if np.isfinite(e.values).all() and np.linalg.norm(e.values) > 0
                ],
            ))

    def EmbedVoice(self, request, context):
        with request_guard(context), self.busy():
            pcm = decode(request.audio, context)
            segments = self.run_diarization(pcm, (1, None, None), lambda *a, **kw: check_active(context))
            embedding = next(iter(getattr(segments, "embeddings", {}).values()), None)
            if embedding is None or not np.isfinite(embedding.values).all() or np.linalg.norm(embedding.values) == 0:
                raise ValueError("No usable voice in the reference audio.")
            return pb.EmbedVoiceReply(vector=embedding.values, model_id=embedding.model, speech_seconds=embedding.speech_s)

    def ListVoices(self, request, context):
        return pb.ListVoicesReply(voices=[
            *(pb.Voice(id=key, language="auto", model=QWEN_MODES["TTS_CUSTOM_VOICE_MODEL"]) for key in VOICES),
            pb.Voice(id="qwen3-clone", language="auto", model=QWEN_MODES["TTS_CLONE_MODEL"], cloning=True),
            pb.Voice(id="qwen3-voice-design", language="auto", model=QWEN_MODES["TTS_VOICE_DESIGN_MODEL"]),
        ])

    def start_worker(self, context):
        worker_socket = self.runtime / "qwen-tts/worker.sock"
        if self.worker is None or self.worker.poll() is not None:
            worker_socket.unlink(missing_ok=True)
            env = dict(os.environ, XDG_RUNTIME_DIR=str(self.runtime), TTS_WORKER_SOCKET=str(worker_socket))
            env.update({key: str(self.models / model) for key, model in QWEN_MODES.items()})
            self.worker = subprocess.Popen(
                ["/opt/venv-qwen/bin/python", "-m", "qwen_tts_worker.main"], env=env,
            )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and self.worker.poll() is None:
            check_active(context)
            try:
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.connect(str(worker_socket))
                return UnixTtsClient(worker_socket, load_timeout_s=300, generation_timeout_s=900)
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("Qwen worker did not start.")

    def suspend(self):
        with self.lock:
            if self.worker is not None and self.worker.poll() is None:
                client = UnixTtsClient(self.runtime / "qwen-tts/worker.sock", load_timeout_s=100, generation_timeout_s=900)
                asyncio.run(client.suspend())
            for name in ("asr", "diarizer"):
                if name in self.__dict__:
                    getattr(self, name).release_gpu()
            empty_cache()

    def resume(self):
        # Restore only the model required by the next voice operation.
        pass

    def close(self):
        if self.worker is not None and self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()

    def Synthesize(self, request, context):
        with request_guard(context), self.busy(), tempfile.TemporaryDirectory(dir=self.runtime) as directory:
            clone, voice, language, speed, rate = synthesis_settings(request)
            reference = None
            if clone:
                source = Path(directory) / "source.wav"
                pcm = decode(request.reference_audio, context)
                with wave.open(str(source), "wb") as handle:
                    handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                    handle.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
                reference = prepare_reference(source, Path(directory), self.vad, ReferenceLimits(3, 30, -60, 0.01)).path
            client = self.start_worker(context)
            mode = TtsMode.CLONE if clone else TtsMode.CUSTOM_VOICE
            if request.instructions:
                mode = TtsMode.VOICE_DESIGN
            instructions, reference_text = request.instructions or None, request.reference_text or None
            parts = plan_parts(request.text, mode is TtsMode.VOICE_DESIGN)
            pending = b""
            with asyncio.Runner() as runner:
                for index, part in enumerate(parts):
                    check_active(context)
                    body = SynthesisRequest(part.text, mode, language, voice, instructions=instructions, reference_path=reference,
                                            reference_text=reference_text)
                    # VoiceDesign : la voix est redessinee a chaque appel ; on la fige via la 1re partie.
                    sample = bytearray() if mode is TtsMode.VOICE_DESIGN and index == 0 and len(parts) > 1 else None
                    if speed != 1 or rate != TTS_RATE:
                        rendered = runner.run(client.synthesize(body))
                        if sample is not None:
                            with wave.open(io.BytesIO(rendered.audio_wav)) as handle:
                                sample += handle.readframes(handle.getnframes())
                        filters = _atempo_filters(speed) or ["anull"]
                        pending += subprocess.check_output(
                            ["ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0",
                             "-af", ",".join(filters), "-ar", str(rate), "-ac", "1", "-f", "s16le", "pipe:1"],
                            input=rendered.audio_wav,
                        )
                    else:
                        stream = client.stream(body)
                        try:
                            while (chunk := runner.run(anext(stream, None))) is not None:
                                if sample is not None:
                                    sample += chunk
                                pending += chunk
                                while len(pending) > 32768:
                                    yield pb.AudioChunk(pcm_s16le=pending[:32768], sample_rate=rate)
                                    pending = pending[32768:]
                                    check_active(context)
                        finally:
                            runner.run(stream.aclose())
                    pending += bytes(rate * part.pause_after_ms // 1000 * 2)
                    while len(pending) > 32768:
                        yield pb.AudioChunk(pcm_s16le=pending[:32768], sample_rate=rate)
                        pending = pending[32768:]
                    if sample is not None:
                        try:
                            reference = design_reference(bytes(sample), directory, self.vad)
                            mode, instructions, reference_text = TtsMode.CLONE, None, part.text
                        except InvalidReferenceError:
                            LOG.warning("VoiceDesign sample unusable as clone reference; keeping design mode.")
            yield pb.AudioChunk(pcm_s16le=pending, sample_rate=rate, final=True)


def main():
    args = parse_args()
    models = Path(os.environ["SERVEURIA_MODELS_DIR"])
    state = StateTracker()
    with tempfile.TemporaryDirectory(prefix="sia-voice-") as runtime:
        engine = VoiceEngine(models, state, Path(runtime))
        state.set_ready()
        try:
            from engine_memory import standby_socket

            with standby_socket(args.socket, engine.suspend, engine.resume):
                serve(args.socket, args.engine_id or "voice", "audio", "0.5.1",
                      ["transcribe", "diarize", "embed_voice", "synthesize"],
                      register=lambda server: rpc.add_AudioServicer_to_server(engine, server), state=state)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
