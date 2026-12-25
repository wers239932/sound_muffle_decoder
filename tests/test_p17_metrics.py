import unittest

import numpy as np
import pandas as pd

from src.metrics_extra import clean_window_stats, decomp_np, summarize_metrics_df
from src.p17_scenes import component_projection


class MetricsTests(unittest.TestCase):
    def test_invalid_clip_cannot_disappear_from_mean(self):
        df = pd.DataFrame(dict(bucket="non_voice", kind="ambient", SDR=[0.3, np.nan]))
        with self.assertRaisesRegex(ValueError, "SDR"):
            summarize_metrics_df(df, ["kind"], decimals=None)

    def test_correlated_sources_keep_legacy_metrics(self):
        u = np.array([1., -1., 1., -1.])
        v = np.array([1., 1., -1., -1.])
        for rho in (0.5, 0.99, -0.5):
            speech = rho * u + np.sqrt(1 - rho**2) * v
            for sign in (-1, 1):
                pred = u + sign * speech
                diag = {}
                result = decomp_np(pred, speech, u, diagnostics=diag)
                self.assertEqual(result, decomp_np(pred, speech, u))
                self.assertAlmostEqual(sum(result[:3]), 100 / (1 + sign * rho))
                self.assertAlmostEqual(diag["coef_n"], 1.)
                self.assertAlmostEqual(diag["coef_s"], sign)
                self.assertAlmostEqual(diag["proj_balance_pct"], 100.)
                self.assertAlmostEqual(diag["proj_cross_pct"] + sum(result[:3]), 100.)
                self.assertAlmostEqual(diag["proj_cond"], np.linalg.cond(np.stack([u, speech], 1)))

    def test_separate_sources_distinguish_unequal_gains_from_residual(self):
        a, b, c, err = np.random.default_rng(45).standard_normal((4, 32000))
        b += 0.5 * a
        y = a + 0.2 * b - 0.4 * c + 0.1 * err
        diag = {}
        fracs, _, _, residual = component_projection(y, [a, b, c], diagnostics=diag)
        self.assertLess(100 * residual, decomp_np(y, c, a + b)[2])
        self.assertAlmostEqual(100 * (sum(fracs) + residual) + diag["proj_cross_pct"], 100.)
        self.assertGreater(diag["proj_cross_pct"], 0.)

    def test_singular_and_silent_cases(self):
        u = np.array([1., -1., 1., -1.])
        diag = {}
        decomp_np(u, u, u, diagnostics=diag)
        self.assertTrue(np.isinf(diag["proj_cond"]))
        self.assertAlmostEqual(diag["proj_balance_pct"], 100.)
        self.assertEqual(decomp_np(u * 0, u, u, diagnostics=diag), (0.,) * 4)
        self.assertTrue(np.isnan(diag["proj_balance_pct"]))

    def test_clean_window_peak_in_tail(self):
        x = np.zeros(320 * 99 + 10)
        x[-10:] = 0.1
        stats = clean_window_stats(x)
        self.assertAlmostEqual(stats["clean_max_20ms_db"], -20.)
        self.assertLess(stats["clean_p95_20ms_db"], -120.)
