"""Tests for the phase-18 R06 multi-component recovery module."""

import unittest

import numpy as np
import torch

from src.p18_r06 import TwoCorrectors, aux_loss, layer_targets


class TestLayerSplit(unittest.TestCase):
    def _mtr(self):
        rng = np.random.default_rng(0)
        n = 12
        src1 = rng.normal(0, 0.01, (n, 32000)).astype(np.float32)
        src2 = rng.normal(0, 0.01, (n, 32000)).astype(np.float32)
        src3 = rng.normal(0, 0.01, (n, 32000)).astype(np.float32)
        meta = [
            dict(family="ambient_transient", src2_group="transient", src3_group=""),
            dict(family="ambient_varying", src2_group="varying", src3_group=""),
            dict(
                family="ambient_transient_bgspeech",
                src2_group="transient",
                src3_group="bgspeech",
            ),
            dict(family="clean", src2_group="", src3_group=""),
        ] * 3
        # absent components are zero themselves (as in the real scenes);
        # clean rows have all sources zero
        for i, r in enumerate(meta):
            if r["family"] == "clean":
                src1[i] = 0.0
            if not r["src2_group"]:
                src2[i] = 0.0
            if not r["src3_group"]:
                src3[i] = 0.0
        return dict(src1=src1, src2=src2, src3=src3, noise=src1 + src2 + src3), meta

    def test_layers_sum_to_noise(self):
        mtr, meta = self._mtr()
        l1, l2 = layer_targets(mtr, meta)
        self.assertLessEqual(float(np.abs(l1 + l2 - mtr["noise"]).max()), 1e-6)
        # ambient_varying: varying goes to layer1 (exactly src1+src2), layer2 zero
        self.assertLessEqual(float(np.abs(l2[1::4]).max()), 0.0)
        self.assertLessEqual(
            float(np.abs(l1[1::4] - (mtr["src1"] + mtr["src2"])[1::4]).max()), 1e-7
        )
        self.assertGreater(float(np.abs(l1[1::4]).max()), 0.0)
        # clean: both layers zero
        self.assertLessEqual(float(np.abs(l1[3::4]).max()), 0.0)
        self.assertLessEqual(float(np.abs(l2[3::4]).max()), 0.0)


class TestModel(unittest.TestCase):
    def test_zero_init_identity_and_shapes(self):
        torch.manual_seed(0)
        m = TwoCorrectors()
        x = torch.randn(4, 32000)
        base = torch.randn(4, 32000)
        out = m(x, base)
        self.assertTrue(torch.isfinite(out["wav_n"]).all())
        torch.testing.assert_close(out["layer1"] + out["corr2"], out["wav_n"])
        self.assertEqual(float(aux_loss(out, base, torch.zeros_like(base)).detach()), 0.)
        self.assertEqual(out["cplx_n"].shape[1], 2)
        self.assertEqual(out["cplx_n"].shape[2], 256)
        # zero-init corrections: output equals the frozen base
        self.assertLessEqual(float((out["wav_n"] - base).abs().max()), 1e-6)

    def test_aux_loss_zero_on_perfect_corrections(self):
        torch.manual_seed(0)
        m = TwoCorrectors()
        x = torch.randn(4, 32000)
        base = torch.randn(4, 32000)
        l1 = torch.randn(4, 32000)
        l2 = torch.randn(4, 32000)
        with torch.no_grad():
            c1 = m.corr1(x)["corr"]
            c2 = m.corr2(x)["corr"]
        out = dict(layer1=l1, corr2=l2)
        self.assertLessEqual(float(aux_loss(out, l1, l2)), 1e-7)
        self.assertGreater(float(aux_loss(dict(layer1=c1, corr2=c2), l1, l2)), 0.0)


if __name__ == "__main__":
    unittest.main()
