import unittest

from src.p18_event_control import controls


class ControlTest(unittest.TestCase):
    def test_ncc_can_reward_distortion(self):
        rows = dict(controls())
        self.assertLess(rows["truth"]["ncc"], .15)
        self.assertGreater(rows["half_bed"]["ncc"], .15)
        self.assertAlmostEqual(rows["truth"]["ncc"], rows["quiet"]["ncc"])
        self.assertAlmostEqual(rows["quiet"]["event_gain"], .01)
        self.assertAlmostEqual(rows["speech_leak"]["speech_gain"], .5)
        for label, expected in [("truth", 1), ("half_bed", 1), ("missing", 0), ("inverted", -1)]:
            self.assertAlmostEqual(rows[label]["paired_gain"], expected)
