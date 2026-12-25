"""Tests for the phase-18 shared w_env rule (src.p18_train.resolve_w_env).

Plan: read ck.get("w_env") once after the SHA-256 check of the D1 45@41
checkpoint. Missing key or None -> take 0.455580 from RUN_LOG_17 (block D1,
seed 45; also src.p17_queue.D1_W_ENV[45]). A present key must be finite and
match 0.455580 within 1e-7; on contradiction stop the pair and check the
weights' origin.
"""

import unittest

from src.p18_train import resolve_w_env


class TestResolveWEnv(unittest.TestCase):
    def test_missing_key(self):
        self.assertEqual(resolve_w_env({}), 0.455580)

    def test_none_value(self):
        self.assertEqual(resolve_w_env({"w_env": None}), 0.455580)

    def test_matching_key(self):
        self.assertEqual(resolve_w_env({"w_env": 0.45558}), 0.45558)

    def test_matching_key_within_tolerance(self):
        v = resolve_w_env({"w_env": 0.45558005})  # 5e-8 off, inside 1e-7
        self.assertAlmostEqual(v, 0.45558005, places=8)

    def test_contradictory_value_stops(self):
        for bad in (0.4555802, 0.5):  # 2e-7 off is already a contradiction
            with self.assertRaises(ValueError):
                resolve_w_env({"w_env": bad})

    def test_non_finite_value_stops(self):
        for bad in (float("nan"), float("inf"), -1.0):
            with self.assertRaises(ValueError):
                resolve_w_env({"w_env": bad})


if __name__ == "__main__":
    unittest.main()
