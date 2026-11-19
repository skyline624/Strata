import unittest
from types import SimpleNamespace

import numpy as np

from transcription_server.asr.nemo_parakeet import NemoParakeetEngine
from transcription_server.audio import SAMPLE_RATE
from transcription_server.pipeline import _transcrire


class FailingVad:
    name = "vad-en-panne"

    def plan(self, audio):
        raise OSError("modele illisible")


class Asr:
    def transcribe(self, audio, language):
        raise AssertionError("aucune transcription sans fenetres VAD")


class FakeModel:
    """Rend une phrase anglaise pour toute entree de plus de 10 s (ou toujours si `english`), sinon du francais."""

    def __init__(self, english=False):
        self.english = english
        self.calls = []

    def transcribe(self, paths, timestamps):
        import wave

        with wave.open(paths[0], "rb") as handle:
            seconds = handle.getnframes() / handle.getframerate()
        self.calls.append(seconds)
        text = "the cat and the dog" if self.english or seconds > 10 else "bonjour"
        words = [{"word": w, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, w in enumerate(text.split())]
        return [SimpleNamespace(timestamp={"word": words}, text=text)]


class TranscriptionGuardTests(unittest.TestCase):
    def test_vad_failure_fails_instead_of_transcribing_without_vad(self):
        pcm = np.zeros(SAMPLE_RATE * 5, dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "vad-en-panne"):
            _transcrire(pcm, Asr(), "fr", 480, 15, FailingVad())

    def test_english_output_is_retried_in_ten_second_chunks(self):
        model = FakeModel()
        engine = NemoParakeetEngine(model, "fake", "cpu")
        words = engine.transcribe(np.zeros(SAMPLE_RATE * 30, dtype=np.float32), "fr")
        self.assertEqual(model.calls, [30, 10, 10, 10])
        self.assertEqual([w.text for w in words], ["bonjour"] * 3)

    def test_short_window_is_not_retried(self):
        model = FakeModel(english=True)
        engine = NemoParakeetEngine(model, "fake", "cpu")
        engine.transcribe(np.zeros(SAMPLE_RATE * 8, dtype=np.float32), "fr")
        self.assertEqual(len(model.calls), 1)


if __name__ == "__main__":
    unittest.main()
