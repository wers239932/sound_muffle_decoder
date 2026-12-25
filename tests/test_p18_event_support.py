import unittest
from unittest.mock import patch
import numpy as np
from src import p17_scenes as sc
from src.p18_event_support import relative_event, support_rms, support_unit


class EventSupportTests(unittest.TestCase):
    def test_thresholds_and_hop_offsets(self):
        # Physically identical event before and after a 1ms length change or sub-hop shift.
        for ln in [1200, 1216, 1264, 2048]:
            event = (1 - 2 * (np.arange(ln) % 2)).astype("float32")
            for off in [0, 1, 71, 72, 73, 127]:
                st = 8192 + off
                t = np.zeros(32000, "float32")
                t[st : st + ln] = event * 0.003
                v = support_unit(t, [(st, st + ln)])
                self.assertAlmostEqual(support_rms(v, [(st, st + ln)]), 1.0, places=6)

    def test_multiple_windows_sample_weighted(self):
        x = np.array([1, 1, 0, 0, 3], np.float32)
        self.assertAlmostEqual(support_rms(x, [(4, 5), (0, 2)]), np.sqrt(11 / 3))

    def test_exact_local_level_and_shared_scaling(self):
        r = np.random.default_rng(775)
        e = r.normal(0, 0.043, 2048).astype("float32")
        b = r.normal(0, 0.016, 32000).astype("float32")
        i = 10000
        for lev in (-20.0, -12.0, 0.0):
            scaled = relative_event(e, b, i, lev)
            for common in (0.032, 0.5, 1.0):
                achieved = 20 * np.log10(
                    support_rms(scaled * common, [(0, len(e))])
                    / support_rms(common * b, [(i, i + len(e))])
                )
                self.assertAlmostEqual(achieved, lev, places=5)

    def test_bad_support_and_silence(self):
        z = np.zeros(32000, "float32")
        for iv in ([], [(15, 15)], [(1, 11), (10, 15)], [(3, 33000)], [(3.5, 5)]):
            with self.subTest(iv=iv), self.assertRaises(ValueError):
                support_unit(z, iv)
        with self.assertRaises(ValueError):
            sc.unit_active(z)
        with self.assertRaises(ValueError):
            relative_event(np.ones(100, "float32"), z, 5, -12)
        for mode in ("legacy", "support"):
            with patch.object(
                sc, "read_audio_16k", return_value=np.zeros(80000, "float32")
            ):
                pool = sc.Cycler(
                    [{"path": "a"}, {"path": "b"}], np.random.default_rng(0)
                )
                with self.assertRaisesRegex(ValueError, "empty event"):
                    sc.transient_track(
                        pool, np.random.default_rng(112), set(), event_level=mode
                    )

    def test_existing_transient_api_and_new_path(self):
        x = np.linspace(-0.1, 0.2, 80000, dtype=np.float32)
        with patch.object(sc, "read_audio_16k", return_value=x):
            data = []
            for kw in ({}, {"event_level": "legacy"}, {"event_level": "support"}):
                pool = sc.Cycler(
                    [{"path": "a"}, {"path": "b"}], np.random.default_rng(0)
                )
                data.append(
                    sc.transient_track(pool, np.random.default_rng(112), set(), **kw)
                )
        self.assertTrue(np.array_equal(data[0][0], data[1][0]))
        self.assertEqual(data[0][1:], data[2][1:])
        self.assertAlmostEqual(support_rms(*data[2][:2]), 1.0, places=6)
