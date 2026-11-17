"""Run on a server or CI, not on the owner's PC: python3 -m unittest tools/talktrack-import/test_talktrack_import.py"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
from talktrack_import import select_turns  # noqa: E402


def seg(start, end, speaker):
    return {"start": start, "end": end, "speaker": speaker, "text": ""}


class SelectTurnsTest(unittest.TestCase):
    def test_keeps_the_longest_clean_turns_up_to_the_cap_in_time_order(self):
        segments = [seg(0, 50, "A"), seg(60, 100, "A"), seg(110, 125, "A"), seg(130, 133, "A"), seg(200, 210, "B")]
        turns, clean = select_turns(segments, "A", cap=100)
        self.assertTrue(clean)
        self.assertEqual(sorted(turns), turns)
        total = sum(e - s for s, e in turns)
        self.assertLessEqual(total, 100)
        self.assertGreater(total, 90)  # 49.8 + 39.8 fit, 14.8 does not, the 2.8 s turn does

    def test_skips_turns_that_talk_over_another_speaker(self):
        turns, clean = select_turns([seg(0, 10, "A"), seg(5, 12, "B"), seg(20, 30, "A")], "A")
        self.assertTrue(clean)
        self.assertEqual(len(turns), 1)
        self.assertGreater(turns[0][0], 19.9)

    def test_falls_back_to_overlapped_turns_when_nothing_is_clean(self):
        turns, clean = select_turns([seg(0, 10, "A"), seg(0, 10, "B")], "A")
        self.assertFalse(clean)
        self.assertEqual(len(turns), 1)

    def test_short_turns_are_ignored(self):
        self.assertEqual(select_turns([seg(0, 1, "A")], "A"), ([], False))


if __name__ == "__main__":
    unittest.main()
