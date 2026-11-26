import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import studio_voice
from qwen_tts_worker.domain import GenerateCommand, Mode
from qwen_tts_worker.model_manager import QwenModelAdapter, QwenModelManager
from studio_voice import StateTracker, VoiceEngine, pb, plan_parts
from transcription_server.tts.domain import TtsMode
from transcription_server.tts.text import segment_text

SENTENCE = "Ceci est une phrase de narration assez longue pour le test."


class SegmentTests(unittest.TestCase):
    def test_sentences_are_packed_up_to_the_limit(self):
        parts = segment_text(" ".join([SENTENCE] * 30), 700)
        self.assertLess(len(parts), 30)
        self.assertTrue(all(len(part.text) <= 700 for part in parts))
        self.assertEqual(" ".join(part.text for part in parts), " ".join([SENTENCE] * 30))
        self.assertEqual(parts[0].pause_after_ms, 350)

    def test_design_plan_starts_with_a_voice_sample(self):
        parts = plan_parts(" ".join([SENTENCE] * 30), designed=True)
        self.assertGreaterEqual(len(parts[0].text), 100)
        self.assertLessEqual(len(parts[0].text), 400)
        self.assertTrue(all(len(part.text) <= 700 for part in parts[1:]))
        self.assertEqual(" ".join(part.text for part in parts), " ".join([SENTENCE] * 30))
        self.assertEqual(len(plan_parts("Bonjour.", designed=True)), 1)


class FakeModel:
    def __init__(self):
        self.calls = []

    def _call(self, name, **options):
        self.calls.append((name, options))
        return [[0.0]], 24000

    def generate_voice_design(self, **options):
        return self._call("generate_voice_design", **options)

    def generate_voice_design_streaming(self, **options):
        yield ([0.0], 24000, {})
        self.calls.append(("generate_voice_design_streaming", options))


class AdapterSamplingTests(unittest.TestCase):
    command = GenerateCommand(Mode.DESIGN, "Bonjour.", instruct="voix grave")

    def adapter(self, backend):
        return QwenModelAdapter(FakeModel(), Mode.DESIGN, backend=backend, chunk_size=8,
                                sampling={"temperature": 0.7, "top_k": 30}, seed=7)

    def test_seed_is_reset_before_every_part_and_sampling_is_passed(self):
        torch = SimpleNamespace(seeds=[], manual_seed=lambda seed: torch.seeds.append(seed))
        adapter = self.adapter("standard")
        with mock.patch.dict(sys.modules, {"torch": torch}):
            adapter.generate(self.command)
            adapter.generate(self.command)
        self.assertEqual(torch.seeds, [7, 7])
        _, options = adapter._model.calls[0]
        self.assertEqual((options["temperature"], options["top_k"]), (0.7, 30))
        self.assertEqual((options["subtalker_temperature"], options["subtalker_top_k"]), (0.7, 30))

    def test_cuda_graphs_streaming_gets_main_sampling_only(self):
        torch = SimpleNamespace(seeds=[], manual_seed=lambda seed: torch.seeds.append(seed))
        adapter = self.adapter("cuda_graphs")
        with mock.patch.dict(sys.modules, {"torch": torch}):
            list(adapter.stream(self.command))
        self.assertEqual(torch.seeds, [7])
        name, options = adapter._model.calls[0]
        self.assertEqual(name, "generate_voice_design_streaming")
        self.assertEqual((options["temperature"], options["top_k"]), (0.7, 30))
        self.assertFalse([key for key in options if key.startswith("subtalker_")])


class ModelResidencyTests(unittest.TestCase):
    def test_two_tts_modes_reuse_initialized_weights_after_standby(self):
        events = []

        def load(mode, model):
            events.append(("load", model))
            return SimpleNamespace(suspend=lambda: events.append(("suspend", model)),
                                   resume=lambda: events.append(("resume", model)))

        manager = QwenModelManager({Mode.CLONE: "clone", Mode.CUSTOM: "custom"}, load, lambda: None, 0)
        manager.load(Mode.CLONE)
        manager.load(Mode.CUSTOM)
        manager.suspend()
        self.assertEqual(manager.health()["state"], "sleeping")
        manager.load(Mode.CLONE)
        manager.load(Mode.CUSTOM)
        self.assertEqual(events, [("load", "clone"), ("suspend", "clone"), ("load", "custom"),
                                  ("suspend", "custom"), ("resume", "clone"), ("suspend", "clone"),
                                  ("resume", "custom")])


class FakeClient:
    def __init__(self):
        self.bodies = []

    async def stream(self, body):
        self.bodies.append(body)
        for _ in range(2):
            yield bytes(24000 * 2 * 2)  # 2 s de silence par morceau

    async def synthesize(self, body):
        self.bodies.append(body)
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setparams((1, 2, 24000, 0, "NONE", ""))
            handle.writeframes(bytes(24000 * 2 * 4))
        return SimpleNamespace(audio_wav=output.getvalue())


class Context:
    def is_active(self):
        return True

    def abort(self, code, message):
        raise RuntimeError(code, message)


class DesignToCloneTests(unittest.TestCase):
    def run_design(self, reference, **options):
        client = FakeClient()
        text = " ".join([SENTENCE] * 30)
        with tempfile.TemporaryDirectory() as runtime:
            engine = VoiceEngine(Path("/models"), StateTracker(), Path(runtime))
            engine.vad = object()
            engine.start_worker = lambda context: client
            prepared = []

            def prepare(source, directory, vad, limits):
                with wave.open(str(source)) as handle:
                    prepared.append((source.name, handle.getnframes()))
                return reference(source)

            with mock.patch.object(studio_voice, "prepare_reference", prepare), \
                    mock.patch.object(studio_voice.subprocess, "check_output", lambda *a, **k: bytes(4)):
                chunks = list(engine.Synthesize(pb.SynthesizeRequest(
                    text=text, voice="qwen3-voice-design", instructions="voix grave", language="fr", **options),
                    Context()))
        self.assertTrue(chunks[-1].final)
        return client.bodies, prepared

    def check_switch(self, options):
        bodies, prepared = self.run_design(lambda source: SimpleNamespace(path=Path("ref.wav")), **options)
        self.assertGreater(len(bodies), 1)
        self.assertEqual(bodies[0].mode, TtsMode.VOICE_DESIGN)
        self.assertEqual(bodies[0].instructions, "voix grave")
        self.assertEqual(prepared, [("design.wav", 96000)])
        for body in bodies[1:]:
            self.assertEqual(body.mode, TtsMode.CLONE)
            self.assertIsNone(body.instructions)
            self.assertEqual(body.reference_path, Path("ref.wav"))
            self.assertEqual(body.reference_text, bodies[0].text)

    def test_streaming_path_switches_to_clone_after_the_first_part(self):
        self.check_switch({})

    def test_speed_path_uses_the_native_audio_as_reference(self):
        self.check_switch({"speed": 1.5})

    def test_unusable_sample_keeps_design_mode(self):
        from transcription_server.tts.reference import InvalidReferenceError

        def refuse(source):
            raise InvalidReferenceError("trop court")

        bodies, prepared = self.run_design(refuse)
        self.assertEqual(len(prepared), 1)
        self.assertTrue(all(body.mode is TtsMode.VOICE_DESIGN for body in bodies))


if __name__ == "__main__":
    unittest.main()
