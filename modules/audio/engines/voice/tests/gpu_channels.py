"""Exercise VoiceDesign and separate-channel ASR with a synthetic French stereo recording."""
import tempfile
import wave
from pathlib import Path

import numpy as np

from studio_voice import StateTracker, VoiceEngine, pb


class Context:
    def is_active(self):
        return True

    def abort(self, code, message):
        raise RuntimeError(code, message)


def render(engine, text, voice, instructions=""):
    chunks = list(engine.Synthesize(pb.SynthesizeRequest(
        text=text, voice=voice, instructions=instructions, language="fr"), Context()))
    assert chunks[-1].final and chunks[-1].sample_rate == 24000
    samples = np.frombuffer(b"".join(chunk.pcm_s16le for chunk in chunks), dtype="<i2")
    assert len(samples) > 24000
    return samples


with tempfile.TemporaryDirectory() as runtime:
    engine = VoiceEngine(Path("/models"), StateTracker(), Path(runtime))
    try:
        left = render(engine, "Bonjour, nous allons préparer le repas ensemble.", "qwen3-voice-design",
                      "Une voix française douce et calme.")
        right = render(engine, "Je regarde les étoiles dans le ciel.", "ryan")
        engine.close()
        offset = 12000
        frames = np.zeros((max(len(left), offset + len(right)), 2), dtype="<i2")
        frames[:len(left), 0] = left
        frames[offset:offset + len(right), 1] = right
        path = Path(runtime) / "conversation.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((2, 2, 24000, 0, "NONE", ""))
            out.writeframes(frames.tobytes())
        request = pb.TranscribeRequest(audio=pb.AudioInput(path=str(path)), language="fr", split_channels=True,
                                       channel_diarization=pb.DiarizeRequest(num_speakers=1))
        transcript = list(engine.Transcribe(request, Context()))[-1].result
        assert transcript.channels_aligned and len({s.speaker for s in transcript.segments if s.speaker}) == 2
        assert all(s.words for s in transcript.segments)
        assert "repas" in transcript.text.lower() and "ciel" in transcript.text.lower(), transcript.text
        assert any(a.speaker != b.speaker and a.start < b.end and b.start < a.end
                   for a in transcript.segments for b in transcript.segments)
        print(transcript.text, flush=True)
    finally:
        engine.close()
