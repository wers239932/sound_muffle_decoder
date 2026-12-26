import unittest
import torch
from src.sound_only_train import ARMS, target_prediction, objective


class SoundOnlyTest(unittest.TestCase):
    def test_alignment(self):
        x = torch.arange(64000).reshape(1, -1)
        for arm in ARMS:
            y = target_prediction(lambda z: {'wav_n': z}, x, arm)
            self.assertTrue(torch.equal(y, x[:, 16000:32000]))

    def test_objective_uses_target_only(self):
        rng = torch.Generator().manual_seed(72)
        y = torch.randn(2, 16000, generator=rng, requires_grad=True)
        s, n = torch.randn(2, 2, 64000, generator=rng)
        n[0, 16000:32000] = 0
        loss, stats = objective(y, s, n)
        self.assertEqual(stats['clean_count'], 1)
        for a in (s, n):
            a[:, :16000] = 77
            a[:, 32000:] = -55
        other, _ = objective(y, s, n)
        torch.testing.assert_close(loss, other, atol=0, rtol=0)
        other.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
