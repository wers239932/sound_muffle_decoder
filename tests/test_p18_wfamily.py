"""Tests for the phase-18 W family: loss split, spike penalty, T07 batch
composition and gradient surgery."""

import unittest

import numpy as np
import torch

from src.losses import compute_noise_loss
from src.p18_wfamily import (
    WIN20,
    control_batches,
    merge_grads,
    spike_penalty,
    split_losses,
    t07_batches,
)

torch.manual_seed(7)


def toy_out(b=2, t=2048):
    """Minimal forward dict matching forward_model's keys (cplx_n is a
    2-channel real tensor [B, 2, 256, T])."""
    wav = torch.randn(b, t) * 0.01
    frames = t // 128 + 1
    cplx = torch.randn(b, 2, 256, frames) * 0.01
    logmag = torch.randn(b, 256, frames) * 0.1
    return {"wav_n": wav, "cplx_n": cplx, "log_mag_n": logmag}


class TestSplitLosses(unittest.TestCase):
    def test_split_matches_compute_noise_loss(self):
        out = toy_out()
        n = torch.randn(2, 2048) * 0.01
        s = torch.randn(2, 2048) * 0.005
        n[1] = 0.0  # one clean clip
        w_env = 0.455580
        total, prot, rest = split_losses(out, n, s, w_env)
        ref, stats = compute_noise_loss(
            out["wav_n"],
            n,
            s,
            out["cplx_n"],
            out["log_mag_n"],
            w_garb_abs=0.55,
            w_sp_abs=2.5,
            w_sp_corr=3.0,
            w_clean=4.0,
        )
        from src.continue_nv import env_mae

        e = env_mae(out["wav_n"], n, legacy=False)
        ref_total = ref + (w_env * e if float(e.detach()) > 0 else 0.0)
        self.assertAlmostEqual(float(total), float(ref_total), places=5)
        self.assertAlmostEqual(float(prot) + float(rest), float(total), places=5)
        self.assertGreater(float(prot), 0.0)
        self.assertGreater(float(rest), 0.0)


class TestSpikePenalty(unittest.TestCase):
    def test_zero_without_clean(self):
        out = toy_out()
        n = torch.randn(2, 2048) * 0.01  # no clean clip
        self.assertEqual(float(spike_penalty(out["wav_n"], n)), 0.0)

    def test_matches_manual_top5(self):
        out = toy_out(b=1, t=3200)
        n = torch.zeros(1, 3200)  # clean
        pen = float(spike_penalty(out["wav_n"], n))
        w = out["wav_n"][0].reshape(-1, WIN20)
        pw = (w**2).mean(dim=-1)
        k = max(1, int(round(0.05 * w.shape[0])))
        manual = float(torch.topk(pw, k).values.mean())
        self.assertAlmostEqual(pen, manual, places=6)
        self.assertGreater(pen, 0.0)


class TestBatchPlans(unittest.TestCase):
    def test_control_one_epoch_per_call(self):
        rng = np.random.default_rng(0)
        clean = np.arange(144)
        non = np.arange(144, 720)
        for _epoch in range(5):
            batches = list(control_batches(rng, clean, non))
            self.assertEqual(len(batches), 90)
            flat = np.concatenate(batches)
            self.assertEqual(len(flat), 720)
            self.assertEqual(len(np.unique(flat)), 720)  # each index exactly once

    def test_t07_composition(self):
        rng = np.random.default_rng(0)
        clean = np.arange(144)
        non = np.arange(144, 720)
        for _epoch in range(5):
            batches = list(t07_batches(rng, clean, non))
            self.assertEqual(len(batches), 90)
            flat = np.concatenate(batches)
            self.assertEqual(len(np.unique(flat)), 720)
            counts = [(b < 144).sum() for b in batches]
            self.assertEqual(sum(counts), 144)
            self.assertEqual(sum(1 for c in counts if c == 2), 54)
            self.assertEqual(sum(1 for c in counts if c == 1), 36)
            self.assertEqual(sum(1 for c in counts if c == 0), 0)


class TestMergeGrads(unittest.TestCase):
    def _setup(self, prot_vec, rest_vec):
        lin = torch.nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(2, 3)[:2])
        x = torch.ones(1, 3, requires_grad=True)

        def f(v):
            return (lin(x) * v).sum()

        # protective gradient
        f(torch.tensor(prot_vec)).backward()
        g_prot = lin.weight.grad.clone()
        lin.zero_grad()
        # restoration gradient
        f(torch.tensor(rest_vec)).backward()
        g_rest = lin.weight.grad.clone()
        lin.zero_grad()
        return lin, g_prot, g_rest

    def test_conflict_removes_projection(self):
        prot = [1.0, 0.0]
        rest = [-2.0, 1.0]  # dot = -2 < 0
        lin, g_prot, g_rest = self._setup(prot, rest)
        lin.weight.grad = g_prot.clone()
        conflict, dot, nprot2 = merge_grads([lin.weight], [g_rest])
        self.assertTrue(conflict)
        self.assertLess(dot, 0.0)
        # merged = g_prot + g_rest - (dot/|g_prot|^2) g_prot
        f = dot / nprot2
        expected = g_prot + g_rest - f * g_prot
        self.assertTrue(torch.allclose(lin.weight.grad, expected, atol=1e-6))
        # the merged gradient is now orthogonal-ish to g_prot in the removed
        # component: (merged - g_prot) . g_prot == 0
        self.assertAlmostEqual(
            float(((lin.weight.grad - g_prot) * g_prot).sum()), 0.0, places=5
        )

    def test_no_conflict_plain_sum(self):
        prot = [1.0, 0.0]
        rest = [2.0, 1.0]  # dot = 2 > 0
        lin, g_prot, g_rest = self._setup(prot, rest)
        lin.weight.grad = g_prot.clone()
        conflict, dot, _ = merge_grads([lin.weight], [g_rest])
        self.assertFalse(conflict)
        self.assertGreater(dot, 0.0)
        self.assertTrue(torch.allclose(lin.weight.grad, g_prot + g_rest, atol=1e-6))

    def test_zero_protective_norm_guarded(self):
        prot = [0.0, 0.0]
        rest = [1.0, 1.0]
        lin, g_prot, g_rest = self._setup(prot, rest)
        lin.weight.grad = g_prot.clone()  # exactly zero
        conflict, dot, nprot2 = merge_grads([lin.weight], [g_rest])
        self.assertFalse(conflict)
        self.assertEqual(nprot2, 0.0)
        self.assertTrue(torch.allclose(lin.weight.grad, g_rest, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
