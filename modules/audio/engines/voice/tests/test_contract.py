import unittest

from studio_voice import counts, pb, synthesis_settings


class AudioContractTests(unittest.TestCase):
    def test_bounds_remain_independent(self):
        self.assertEqual(counts(pb.DiarizeRequest(max_speakers=7)), (None, None, 7))
        self.assertEqual(counts(pb.DiarizeRequest(num_speakers=2)), (2, None, None))
        for request in (
            pb.DiarizeRequest(min_speakers=3, max_speakers=2),
            pb.DiarizeRequest(num_speakers=2, max_speakers=7),
            pb.DiarizeRequest(max_speakers=0),
        ):
            with self.assertRaises(ValueError):
                counts(request)

    def test_preset_and_reference_contract(self):
        preset = pb.SynthesizeRequest(text="Bonjour", voice="vivian", language="fr-FR")
        self.assertEqual(synthesis_settings(preset), (False, "Vivian", "French", 1, 24000))
        preset.reference_audio.path = "/data/reference.wav"
        with self.assertRaisesRegex(ValueError, "reference transcript"):
            synthesis_settings(preset)
        preset.reference_text = "Bonjour"
        self.assertEqual(synthesis_settings(preset), (True, None, "French", 1, 24000))

    def test_voice_design_requires_description_without_reference(self):
        design = pb.SynthesizeRequest(text="Bonjour", language="fr", voice="qwen3-voice-design")
        for invalid in ("", "   ", "a" * 2001):
            design.instructions = invalid
            with self.assertRaises(ValueError):
                synthesis_settings(design)
        design.instructions = "Une voix douce et grave."
        self.assertEqual(synthesis_settings(design), (False, None, "French", 1, 24000))
        design.reference_audio.path = "/data/reference.wav"
        with self.assertRaises(ValueError):
            synthesis_settings(design)
        preset = pb.SynthesizeRequest(text="Bonjour", voice="vivian", instructions=" ")
        with self.assertRaises(ValueError):
            synthesis_settings(preset)
