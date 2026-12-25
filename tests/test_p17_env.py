"""Synthetic checks for Phase 17 training and selection, without checkpoints."""

import unittest

import numpy as np
import pandas as pd
import torch

from src.continue_nv import env_mae, phase17_dual_success
from src.losses import compute_noise_loss
from src.metrics_extra import summarize_metrics_df
from src.p17_smoke import smoke_w_clean_equivalence


class EnvelopeTests(unittest.TestCase):
    def test_absolute_and_relative_floors(self):
        # Clip 0's second frame is below -30 dB. Clip 1's peak is below
        # the absolute floor. Both would dominate if mistakenly included.
        ref = torch.tensor([[0.1, 0.001], [5e-6, 0.0]])
        out = torch.tensor([[0.05, 1.0], [1.0, 1.0]], requires_grad=True)
        loss = env_mae(out, ref, frame_len=1, hop=1)
        self.assertAlmostEqual(loss.item(), 0.5, places=6)
        loss.backward()
        self.assertEqual(torch.count_nonzero(out.grad).item(), 1)
        self.assertLess(out.grad[0, 0].item(), 0.0)
        self.assertGreater(env_mae(out, ref, 1, 1, abs_floor=1e-6).item(), 1.0)

    def test_quiet_nonzero_output_has_restoring_gradient(self):
        ref = torch.full((1, 320), 5e-5)
        for amplitude in (0.0, 1e-7, -1e-7):
            out = torch.full_like(ref, amplitude, requires_grad=True)
            loss = env_mae(out, ref)
            self.assertGreater(loss.item(), 0.99)
            loss.backward()
            self.assertTrue(torch.isfinite(out.grad).all())
            if amplitude:
                self.assertTrue((out.grad * amplitude < 0).all())
        self.assertEqual(env_mae(ref, ref).item(), 0.0)

    def test_no_active_frames_give_differentiable_zero(self):
        out = torch.ones(2, 640, requires_grad=True)
        ref = torch.zeros_like(out)
        ref[1].fill_(5e-6)
        loss = env_mae(out, ref)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(out.grad, torch.zeros_like(out))

    def test_legacy_mask_and_power_clamp(self):
        ref = torch.full((1, 320), 5e-6)
        out = torch.full_like(ref, 2e-4)
        self.assertEqual(env_mae(out, ref).item(), 0.0)
        # Historical loss uses (2e-4 - sqrt(1e-8)) / 5e-6.
        self.assertAlmostEqual(env_mae(out, ref, legacy=True).item(), 20, places=4)
        self.assertEqual(env_mae(out * 0.01, ref, legacy=True).item(), 0.0)


class CleanLossTests(unittest.TestCase):
    def test_historical_and_explicit_weight(self):
        smoke_w_clean_equivalence()

    def test_clamp_is_applied_after_batch_mean(self):
        ref = torch.zeros(2, 1024)
        spec = torch.zeros(2, 2, 256, 9)
        for ratio, clamped in ((49.95, False), (51.0, True)):
            out = torch.zeros_like(ref)
            out[0].fill_(0.01 * np.sqrt(2 * ratio))
            _, stats = compute_noise_loss(out, ref, ref, spec)
            self.assertEqual(stats["clean_count"], 2)
            self.assertEqual(stats["clean_clamped"], clamped)
            self.assertAlmostEqual(stats["clean"], min(ratio, 50), places=4)
        _, stats = compute_noise_loss(ref, torch.ones_like(ref), ref, spec)
        self.assertEqual(stats["clean_count"], 0)
        self.assertFalse(stats["clean_clamped"])


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(
            {"N%": 10.0, "S%": 3.0, "SDR": 0.0},
            index=["ambient", "transient", "varying"],
        )
        self.candidate = self.base + [2.0, 0.0, 0.2]

    def test_reject_nonfinite_inputs(self):
        self.assertTrue(phase17_dual_success(self.candidate, self.base, 20, 22)[0])
        for bad in (np.nan, np.inf, -np.inf):
            for source in (0, 1):
                for col in self.base.columns:
                    frames = [self.candidate.copy(), self.base.copy()]
                    frames[source].loc["ambient", col] = bad
                    ok, info = phase17_dual_success(*frames, 20, 22)
                    self.assertFalse(ok)
                    self.assertEqual(info["admissible"], 0.0)
                gaps = [20, 22]
                gaps[source] = bad
                ok, _ = phase17_dual_success(self.candidate, self.base, *gaps)
                self.assertFalse(ok)

    def test_selection_uses_unrounded_group_means(self):
        df = self.candidate.assign(kind=self.candidate.index, bucket="non_voice")
        df.loc["transient", "SDR"] = 0.1999
        raw = summarize_metrics_df(df, ["kind"], decimals=None)
        self.assertFalse(phase17_dual_success(raw, self.base, 20, 22)[0])
        self.assertEqual(summarize_metrics_df(df, ["kind"]).loc["transient", "SDR"], 0.2)
