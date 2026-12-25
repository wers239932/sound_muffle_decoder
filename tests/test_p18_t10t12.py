"""Tests for the phase-18 T10/T12 additions: event-window L1 and the
background-voice projection penalty."""

import json
import unittest

import numpy as np
import torch

from src.p18_t10t12 import FIELD, t10_add_fn, t12_add_fn


class TestT10Addition(unittest.TestCase):
    def test_matches_manual_and_zero(self):
        meta = [
            dict(events=json.dumps([[1000, 2000]])),
            dict(events=json.dumps([])),
            dict(events=json.dumps([[500, 900], [8000, 9000]])),
            dict(events=json.dumps([])),
        ]
        out = torch.randn(8, 32000)
        n = torch.randn(8, 32000)
        add = t10_add_fn({}, meta)
        idx_m = np.array([0, 1, 2, 3])
        v = float(add(out, None, None, n, None, idx_m))
        terms = []
        for j, spans in ((0, [[1000, 2000]]), (2, [[500, 900], [8000, 9000]])):
            for a, b in spans:
                a2, b2 = max(0, a - FIELD), min(32000, b + FIELD)
                terms.append(float((out[4 + j, a2:b2] - n[4 + j, a2:b2]).abs().mean()))
        self.assertAlmostEqual(v, float(np.mean(terms)), places=6)
        # no events anywhere -> zero
        meta_empty = [dict(events=json.dumps([]))] * 4
        self.assertEqual(
            float(t10_add_fn({}, meta_empty)(out, None, None, n, None, idx_m)), 0.0
        )


class TestT12Penalty(unittest.TestCase):
    def _sources(self, T=4000, seed=0):
        rng = np.random.default_rng(seed)
        return dict(
            speech=np.stack([rng.normal(0, 0.01, T).astype(np.float32)]),
            src1=np.stack([rng.normal(0, 0.01, T).astype(np.float32)]),
            src2=np.stack([rng.normal(0, 0.01, T).astype(np.float32)]),
            src3=np.stack([np.zeros(T, np.float32)]),
        )

    def test_coef_one_zero_penalty(self):
        mtr = self._sources()
        meta = [dict(src2_group="bgspeech", src3_group="")]
        add = t12_add_fn(mtr, meta)
        out = torch.randn(8, 4000)
        for j in range(4):
            out[4 + j] = torch.from_numpy(mtr["src2"][0])
        v = float(add(out, None, None, None, None, np.array([0, 0, 0, 0])))
        self.assertLess(abs(v), 1e-6)

    def test_coef_half_quarter_penalty(self):
        mtr = self._sources()
        meta = [dict(src2_group="bgspeech", src3_group="")]
        add = t12_add_fn(mtr, meta)
        out = torch.randn(8, 4000)
        for j in range(4):
            out[4 + j] = torch.from_numpy(mtr["src2"][0] * 0.5)
        v = float(add(out, None, None, None, None, np.array([0, 0, 0, 0])))
        self.assertAlmostEqual(v, 0.25, places=4)

    def test_degenerate_collinear_skipped(self):
        mtr = self._sources()
        mtr["src1"] = mtr["src2"].copy()  # collinear with the bg voice
        meta = [dict(src2_group="bgspeech", src3_group="")]
        add = t12_add_fn(mtr, meta)
        out = torch.randn(8, 4000)
        v = float(add(out, None, None, None, None, np.array([0, 0, 0, 0])))
        self.assertEqual(v, 0.0)  # scene skipped -> no qualifying terms

    def test_no_bgspeech_zero(self):
        mtr = self._sources()
        meta = [dict(src2_group="transient", src3_group="ambient")]
        add = t12_add_fn(mtr, meta)
        out = torch.randn(8, 4000)
        self.assertEqual(
            float(add(out, None, None, None, None, np.array([0, 0, 0, 0]))), 0.0
        )

    def test_gradient_flows(self):
        mtr = self._sources()
        meta = [dict(src2_group="bgspeech", src3_group="")]
        add = t12_add_fn(mtr, meta)
        out = torch.randn(8, 4000, requires_grad=True)
        with torch.no_grad():
            target = torch.from_numpy(mtr["src2"][0] * 0.5)
            out2 = out.detach().clone()
            for j in range(4):
                out2[4 + j] = target
        out2 = out2.requires_grad_(True)
        v = add(out2, None, None, None, None, np.array([0, 0, 0, 0]))
        v.backward()
        self.assertTrue(torch.isfinite(out2.grad).all())
        self.assertGreater(float(out2.grad[4:].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
