"""Cross-platform panel validation: same scenes, diverged waveform digests."""

import unittest

import numpy as np
import pandas as pd

from src.p18_panel_guard import panel_diff, validate_metrics_cross


def panel(seed=0, n=3):
    rows = []
    for i in range(n):
        rng = np.random.default_rng(seed * 100 + i)
        x = rng.standard_normal(8).astype(np.float32)
        rows.append(
            dict(
                scene_id=f"s{i}",
                kind="clean" if i == 0 else "ambient",
                category="clean" if i == 0 else "rain",
                source_file="" if i == 0 else f"4-16{i:02d}.wav",
                fg_index=i,
                speaker=f"spk{i}",
                snr_db=6.0 + i,
                input_sha256="a" * 64,
                speech_sha256="b" * 64,
                target_sha256="c" * 64,
            )
        )
    return pd.DataFrame(rows)


class TestPanelDiff(unittest.TestCase):
    def test_same_scenes_diverged_digests(self):
        a = panel()
        b = panel()
        b.loc[0, "input_sha256"] = "d" * 64
        changed, digests = panel_diff(a, b)
        self.assertEqual(changed, [])
        self.assertEqual(digests, ["input_sha256"])

    def test_scene_mismatch_reported(self):
        a = panel()
        b = panel()
        b.loc[1, "category"] = "wind"
        changed, _ = panel_diff(a, b)
        self.assertIn("category", changed)


class TestValidateMetricsCross(unittest.TestCase):
    def setUp(self):
        self.left = pd.DataFrame(
            dict(scene_id=["s0", "s1"], snr_db=[6.0, 12.0], rms_db=[-35.49, -29.15])
        )
        self.right = pd.DataFrame(
            dict(scene_id=["s0", "s1"], snr_db=[6.0, 12.0], rms_db=[-35.46, -29.15])
        )

    def test_within_tolerance(self):
        report = validate_metrics_cross(
            self.left, self.right, dict(snr_db=1e-9, rms_db=0.05)
        )
        self.assertTrue(report["rms_db"]["ok"])
        self.assertAlmostEqual(report["rms_db"]["max_abs_diff"], 0.03)

    def test_beyond_tolerance_raises(self):
        with self.assertRaises(ValueError):
            validate_metrics_cross(self.left, self.right, dict(rms_db=0.01))

    def test_nan_pattern_must_agree(self):
        left = pd.DataFrame(dict(scene_id=["s0", "s1"], rms_db=[-35.0, np.nan]))
        right = pd.DataFrame(dict(scene_id=["s0", "s1"], rms_db=[-35.0, np.nan]))
        report = validate_metrics_cross(left, right, dict(rms_db=0.05))
        self.assertTrue(report["rms_db"]["ok"])
        bad = right.copy()
        bad.loc[1, "rms_db"] = -40.0
        with self.assertRaisesRegex(ValueError, "NaN pattern"):
            validate_metrics_cross(left, bad, dict(rms_db=0.05))

    def test_unaligned_frames_raise(self):
        bad = self.right.copy()
        bad.loc[0, "scene_id"] = "sX"
        with self.assertRaises(ValueError):
            validate_metrics_cross(self.left, bad, dict(rms_db=0.05))


if __name__ == "__main__":
    unittest.main()
