import json
import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.p18_train import pair_slot, check_slots, EPOCHS, STEPS, PAIRS_PER_BATCH
from src.p19_train import arms, mixture_seed
from src.exp9_two_stage_bgvoice import build_model, forward_model


class StudyTests(unittest.TestCase):
    def test_t03_has_all_levels_and_controls(self):
        n = EPOCHS * STEPS * PAIRS_PER_BATCH
        ctrl, pos, lvl = map(np.asarray, zip(*(pair_slot(i) for i in range(n))))
        self.assertTrue((ctrl.reshape(-1, 4).sum(1) == 1).all())
        data = dict(control=ctrl, pos=pos, level=lvl)
        self.assertEqual(sorted(check_slots(data).values()), [337,337,338,338])
        lvl[0] = 0
        with self.assertRaises(ValueError):
            check_slots(data)

    def test_widths(self):
        for width in (14, 20):
            net = build_model("single_gru", base_ch=width).eval()
            with torch.no_grad():
                y = forward_model(net, "single_gru", torch.randn(1, 32000))
            self.assertEqual(y["wav_n"].shape, (1, 32000))
            self.assertTrue(torch.isfinite(y["wav_n"]).all())

    def test_studies(self):
        self.assertEqual(mixture_seed(1),1301)
        self.assertEqual(len({mixture_seed(i) for i in range(1,25)}),24)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            self.assertEqual(arms(root), ("R1","R2","R3"))
            for job in ("init","mixtures","width"):
                (root / "data/experiment.json").write_text(json.dumps(dict(job=job)))
                self.assertEqual(len(arms(root)),2)
