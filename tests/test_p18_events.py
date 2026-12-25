"""Phase 18 C1 regression tests on synthetic data (no corpus, no weights)."""

from __future__ import annotations

import unittest

import numpy as np

from src.p18_events import (
    ENERGY_FLOOR_RMS,
    EV_LEN,
    LENGTH,
    MIN_CORR,
    MATCH_TOL,
    TMPL_MAX_LOWFRAC,
    anti_clip_k,
    calibrate_threshold,
    detect_peaks,
    lowfreq_frac,
    match,
    scale_speech_bg,
    smooth_edges,
)


def _tone(freq: float, length: int, amp: float = 1.0) -> np.ndarray:
    t = np.arange(length) / 16000.0
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class TestSceneMath(unittest.TestCase):
    def test_smooth_edges_zero_at_boundary(self):
        ev = _tone(500.0, EV_LEN, 0.5)
        se = smooth_edges(ev)
        self.assertEqual(len(se), EV_LEN)
        self.assertLess(abs(se[0]), 1e-6)
        self.assertLess(abs(se[-1]), 1e-6)
        # middle untouched
        mid = EV_LEN // 2
        self.assertAlmostEqual(float(se[mid]), float(ev[mid]), places=6)

    def test_scale_speech_bg_ratio(self):
        rng = np.random.default_rng(0)
        s = _tone(200.0, LENGTH, 0.3) + 0.01 * rng.standard_normal(LENGTH)
        b = _tone(900.0, LENGTH, 0.05)
        s2, b2 = scale_speech_bg(s.astype(np.float32), b.astype(np.float32))
        from src.audio_utils import rms

        ratio_db = 20.0 * np.log10(rms(s2) / rms(b2))
        self.assertAlmostEqual(ratio_db, 6.0, places=4)

    def test_anti_clip_k(self):
        loud = np.ones(1000, dtype=np.float32) * 2.0
        k = anti_clip_k(loud * 0.1, loud)
        # float32 rounding may sit a few ulp above 0.99
        self.assertLessEqual(float(np.max(np.abs(loud * k))), 0.99 + 1e-6)
        self.assertLessEqual(k, 1.0)
        quiet = np.ones(1000, dtype=np.float32) * 0.1
        self.assertEqual(anti_clip_k(quiet), 1.0)


class TestDetector(unittest.TestCase):
    def setUp(self):
        self.tmpl = smooth_edges(_tone(1000.0, EV_LEN, 0.4))
        self.pos = 10000

    def _signal_with_event(self, pos, amp=0.2):
        x = 0.05 * _tone(300.0, LENGTH)  # background
        x[pos : pos + EV_LEN] += amp * self.tmpl
        return x.astype(np.float32)

    def test_exact_match(self):
        x = np.zeros(LENGTH, dtype=np.float32)
        x[self.pos : self.pos + EV_LEN] = self.tmpl
        dets, _ = detect_peaks(x, self.tmpl, MIN_CORR)
        m = match(dets, self.pos)
        self.assertIsNotNone(m)
        self.assertLessEqual(abs(m[0] - self.pos), MATCH_TOL)
        self.assertGreater(m[1], 0.99)

    def test_known_delay(self):
        delay = 640
        x = self._signal_with_event(self.pos + delay)
        dets, _ = detect_peaks(x, self.tmpl, MIN_CORR)
        m = match(dets, self.pos + delay)
        self.assertIsNotNone(m)
        self.assertLessEqual(abs(m[0] - (self.pos + delay)), MATCH_TOL)
        # and it must NOT be reported at the undelayed position
        self.assertIsNone(match(dets, self.pos))

    def test_silence_no_peaks(self):
        dets, accepted = detect_peaks(np.zeros(LENGTH), self.tmpl, MIN_CORR)
        self.assertEqual(dets, [])
        self.assertEqual(accepted, [])

    def test_zero_energy_prohibition(self):
        # template placed inside a zero-energy region: correlation must be 0,
        # never NaN
        x = np.zeros(LENGTH, dtype=np.float32)
        dets, _ = detect_peaks(x, self.tmpl, MIN_CORR)
        self.assertEqual(dets, [])

    def test_energy_floor_prohibits_near_silent_windows(self):
        # a perfect template copy scaled below the -60 dBFS floor must NOT be
        # detected: near-silent windows produce arbitrary correlations
        x = np.zeros(LENGTH, dtype=np.float32)
        x[self.pos : self.pos + EV_LEN] = 1e-4 * self.tmpl  # rms ~ 4e-5
        dets, _ = detect_peaks(x, self.tmpl, MIN_CORR)
        self.assertEqual(dets, [])
        # the same copy above the floor IS detected
        x2 = np.zeros(LENGTH, dtype=np.float32)
        x2[self.pos : self.pos + EV_LEN] = 0.05 * self.tmpl
        dets2, _ = detect_peaks(x2, self.tmpl, MIN_CORR)
        self.assertIsNotNone(match(dets2, self.pos))

    def test_nms_distance(self):
        # two copies 300 samples apart: the stronger peak wins NMS; weak
        # positive ripples may remain in `accepted` but only the strong one
        # is a detection at the MIN_CORR floor
        x = self._signal_with_event(self.pos, 0.2)
        x[self.pos + 300 : self.pos + 300 + EV_LEN] += 0.35 * self.tmpl
        dets, accepted = detect_peaks(x, self.tmpl, MIN_CORR)
        self.assertEqual(len(dets), 1)
        self.assertLessEqual(abs(dets[0][0] - (self.pos + 300)), MATCH_TOL)
        # every accepted peak respects the 128 ms separation
        for a in range(len(accepted)):
            for b in range(a + 1, len(accepted)):
                self.assertGreaterEqual(abs(accepted[a][0] - accepted[b][0]), 2048)

    def test_min_corr_floor(self):
        # a weak noisy copy: peaks below 0.15 are not detections
        rng = np.random.default_rng(1)
        x = 0.002 * rng.standard_normal(LENGTH).astype(np.float32)
        dets, accepted = detect_peaks(x, self.tmpl, MIN_CORR)
        for _, c in accepted:
            self.assertGreater(c, 0.0)
        for _, c in dets:
            self.assertGreaterEqual(c, MIN_CORR)

    def test_match_tolerance(self):
        self.assertIsNotNone(match([(10000, 0.5)], 10000 + MATCH_TOL))
        self.assertIsNotNone(match([(10000, 0.5)], 10000 - MATCH_TOL))
        self.assertIsNone(match([(10000, 0.5)], 10000 + MATCH_TOL + 1))


class TestTemplateValidity(unittest.TestCase):
    def test_lowfreq_frac_broadband_vs_rumble(self):
        # a 1 kHz tone crop is broadband by the 300 Hz criterion; a 60 Hz
        # rumble is not
        tone = smooth_edges(_tone(1000.0, EV_LEN, 0.4))
        rumble = smooth_edges(_tone(60.0, EV_LEN, 0.4))
        self.assertLessEqual(lowfreq_frac(tone), 0.05)
        self.assertGreater(lowfreq_frac(rumble), TMPL_MAX_LOWFRAC)

    def test_lowfreq_frac_bounds(self):
        x = np.zeros(EV_LEN, dtype=np.float32)
        self.assertLessEqual(lowfreq_frac(x), 1.0)
        x[: EV_LEN // 4] = 1.0  # step-like: most energy at DC
        self.assertGreater(lowfreq_frac(x), 0.5)


class TestCalibration(unittest.TestCase):
    def test_budget_and_no_tie_splitting(self):
        # 30 minutes, budget 1/min -> <= 30 peaks
        peaks = [[(0, 0.9), (1, 0.5)], [(0, 0.5)], [(0, 0.3)]] * 10
        thr, fp_min = calibrate_threshold(peaks, minutes=30.0)
        # total peaks = 50; at thr=0.5 -> 30 peaks (<= 30) -> minimal group thr
        self.assertAlmostEqual(thr, 0.5, places=6)
        self.assertLessEqual(fp_min, 1.0)

    def test_all_within_budget_keeps_floor(self):
        peaks = [[(0, 0.2)]]  # a single weak peak
        thr, fp_min = calibrate_threshold(peaks, minutes=30.0)
        self.assertEqual(thr, MIN_CORR)
        self.assertAlmostEqual(fp_min, 1.0 / 30.0)

    def test_empty(self):
        thr, fp_min = calibrate_threshold([[], []], minutes=30.0)
        self.assertEqual(thr, MIN_CORR)
        self.assertEqual(fp_min, 0.0)

    def test_ties_never_split(self):
        # 31 peaks all at 0.4: the whole group must be excluded together
        peaks = [[(0, 0.4)] for _ in range(31)]
        thr, fp_min = calibrate_threshold(peaks, minutes=30.0)
        self.assertTrue(np.isinf(thr) or thr > 0.4)


if __name__ == "__main__":
    unittest.main()
