import unittest

from sequences.redaction.suno import valider


class SunoTests(unittest.TestCase):
    def test_validation(self):
        self.assertTrue(valider(style="acoustic piano", paroles="[Verse]\nBonjour")["valide"])
        issues = valider(style="", paroles="a " * 2600)["erreurs"]
        self.assertEqual({item["code"] for item in issues}, {"style_vide", "trop_long"})
