"""Tests for the phase 19 pair-verification module (synthetic data only)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.p19_verify import batch_sequence_hash, branch_facts


class TestBatchSequenceHash(unittest.TestCase):
    def setUp(self):
        self.clean = np.arange(144)
        self.non = 144 + np.arange(576)

    def test_deterministic(self):
        a = batch_sequence_hash(48, self.clean, self.non)
        b = batch_sequence_hash(48, self.clean, self.non)
        self.assertEqual(a, b)
        self.assertNotEqual(a, batch_sequence_hash(49, self.clean, self.non))

    def test_sequence_covers_every_index_once_per_epoch(self):
        from src.p18_wfamily import EPOCHS, control_batches

        for seed in (48, 49):
            rng = np.random.default_rng(seed)
            for _ in range(EPOCHS):
                seen = []
                for idx in control_batches(rng, self.clean, self.non):
                    seen.extend(idx.tolist())
                self.assertEqual(sorted(seen), list(range(720)))


class TestBranchFacts(unittest.TestCase):
    def setUp(self):
        self.clean = np.arange(144)
        self.non = 144 + np.arange(576)

    def test_synthetic_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            import src.p19_verify as V

            old_dir = V.W_DIR
            folder = Path(tmp) / "t09_surgery_v2_test"
            folder.mkdir()
            (folder / "config.json").write_text(
                json.dumps(
                    dict(
                        d1_sha256="a" * 64,
                        seed=48,
                        dl_seed=48,
                        w_env=0.45558,
                    )
                )
            )
            rows = []
            for epoch in (1, 2):
                for step in range(3):
                    conflict = (step % 2) == 0
                    rows.append(
                        dict(
                            tag="t09_surgery_v2_test",
                            epoch=epoch,
                            loss=1.0 + step,
                            prot=0.5,
                            rest=0.5 + step,
                            conflict=conflict,
                            head_mag_update=0.0 if step == 0 else 0.1,
                            dot=-1.0 if conflict else 1.0,
                            prot_norm2=2.0,
                            grad_norm=1.0,
                        )
                    )
            pd.DataFrame(rows).to_csv(folder / "train_log.csv", index=False)
            (folder / "epoch_1.pt").write_bytes(b"x")
            (folder / "epoch_2.pt").write_bytes(b"x")
            (folder / "STOPPED_VIOLATIONS.txt").write_text("stop")
            V.W_DIR = Path(tmp)
            try:
                facts = branch_facts("t09_surgery_v2_test", 48, self.clean, self.non)
            finally:
                V.W_DIR = old_dir
            self.assertEqual(facts["n_steps"], 6)
            self.assertEqual(facts["epochs_saved"], [1, 2])
            self.assertEqual(facts["markers"], ["STOPPED_VIOLATIONS.txt"])
            self.assertTrue(facts["is_surgery"])
            self.assertEqual(facts["conflicts_total"], 4)
            # head_mag_update == 0 on one conflict step per epoch
            self.assertEqual(facts["head_mag_zero_on_conflict"], 2)
            self.assertAlmostEqual(facts["first_loss"], 1.0)
            self.assertIn("batch_hash", facts)


if __name__ == "__main__":
    unittest.main()
