import unittest

import torch

from src.losses import compute_noise_loss


class BinTest(unittest.TestCase):
    def test_target_and_gradient(self):
        generator = torch.Generator().manual_seed(45)
        n = torch.randn(2, 2048, generator=generator) * .01
        s = 4 * n + torch.randn(n.shape, generator=generator) * .001
        z = torch.stft(n, 512, 128, window=torch.hann_window(512), return_complex=True)
        target = torch.stack((z.real, z.imag), dim=1)[:, :, :256]
        def loss(y, **kwargs):
            return compute_noise_loss(n, n, s, y, **kwargs)

        old, stats = loss(target)
        self.assertGreater(stats["sp_bin"], 0)
        self.assertTrue(torch.equal(old, loss(target, sp_bin_mode="legacy")[0]))
        residual, details = loss(target, sp_bin_mode="residual")
        self.assertEqual(details["sp_bin"], 0)
        self.assertTrue(torch.equal(residual, loss(target, sp_bin_mode="off")[0]))
        pred = (target * .5).requires_grad_()
        value, details = loss(pred, sp_bin_mode="residual")
        self.assertGreater(details["sp_bin"], 0)
        self.assertTrue(torch.equal(loss(pred, w_sp_bin=0)[0], loss(pred, sp_bin_mode="off")[0]))
        value.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        with self.assertRaises(ValueError):
            loss(target, sp_bin_mode="unknown")
