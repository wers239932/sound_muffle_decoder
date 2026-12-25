"""Unit tests for the phase-18 T02 residual gate (src/p18_gate.py)."""

import math
import unittest

import numpy as np
import torch

from src.p18_gate import (
    GATE_SUM_MAX,
    ResidualGateNet,
    combine_residual,
    residual_weights,
    res_gate_forward,
)
from src.p17_gate import stft, istft


class TestResidualWeights(unittest.TestCase):
    def test_init_gates_are_third(self):
        net = ResidualGateNet()
        feats = torch.randn(2, 9, 16, 50)
        g, clamp = residual_weights(net(feats))
        self.assertLess(float((g - 1.0 / 3.0).abs().max()), 1e-6)
        self.assertEqual(float(clamp), 0.0)

    def test_clamp_saturates_sum_proportionally(self):
        logits = torch.full((1, 2, 4, 4), 20.0)  # sigmoid ~ 1 each, sum ~ 2
        g, clamp = residual_weights(logits)
        s = float(g.sum(dim=1).max())
        self.assertLessEqual(s, GATE_SUM_MAX + 1e-6)
        self.assertGreater(s, GATE_SUM_MAX - 1e-4)
        self.assertEqual(float(clamp), 1.0)
        # proportional scaling preserves the gate ratio
        ratio = float((g[:, 0] / g[:, 1]).mean())
        self.assertLess(abs(ratio - 1.0), 1e-4)

    def test_no_clamp_below_limit(self):
        logits = torch.zeros(1, 2, 4, 4)  # gates 0.5 each, sum 1.0
        g, clamp = residual_weights(logits)
        self.assertEqual(float(clamp), 0.0)
        self.assertLess(float((g - 0.5).abs().max()), 1e-6)

    def test_sum_above_one_allowed(self):
        # sums between 1 and GATE_SUM_MAX must pass unclamped
        logits = torch.zeros(1, 2, 4, 4)
        logits[:, 0] = 2.0  # sigmoid(2) ~ 0.88
        g, clamp = residual_weights(logits)
        self.assertGreater(float(g.sum(dim=1).max()), 1.0)
        self.assertEqual(float(clamp), 0.0)


class TestCombineResidual(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.specs = [torch.randn(2, 8, 20, dtype=torch.cfloat) for _ in range(3)]

    def test_zero_gates_give_base(self):
        g = torch.zeros(2, 2, 8, 20)
        out = combine_residual(self.specs, g)
        self.assertTrue(torch.equal(out, self.specs[0]))

    def test_single_expert_enable(self):
        g = torch.zeros(2, 2, 8, 20)
        g[:, 0] = 1.0
        self.assertTrue(torch.allclose(combine_residual(self.specs, g), self.specs[1]))
        g[:, 0] = 0.0
        g[:, 1] = 1.0
        self.assertTrue(torch.allclose(combine_residual(self.specs, g), self.specs[2]))

    def test_thirds_give_mean_of_three(self):
        g = torch.full((2, 2, 8, 20), 1.0 / 3.0)
        mean3 = sum(self.specs) / 3.0
        self.assertTrue(
            torch.allclose(combine_residual(self.specs, g), mean3, atol=1e-6)
        )


class TestResGateForward(unittest.TestCase):
    def test_init_output_equals_mean3(self):
        torch.manual_seed(11)
        net = ResidualGateNet()
        x = np.random.randn(3, 32000).astype(np.float32)
        base = np.random.randn(3, 32000).astype(np.float32)
        env = np.random.randn(3, 32000).astype(np.float32)
        c3 = np.random.randn(3, 32000).astype(np.float32)
        out = res_gate_forward(net, x, base, env, c3)
        mean3 = (base + env + c3) / 3.0
        self.assertLess(float(np.max(np.abs(out - mean3))), 1e-5)

    def test_istft_roundtrip_exact(self):
        torch.manual_seed(3)
        x = torch.randn(2, 32000)
        self.assertLess(float(torch.max(torch.abs(istft(stft(x)) - x))), 1e-6)


if __name__ == "__main__":
    unittest.main()
