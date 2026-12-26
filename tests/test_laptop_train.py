"""Small tests of checkpoint continuation and paired batch order."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import laptop_train as worker


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.randn(()))

    def forward(self, x):
        return {"wav_n": x * self.gain, "cplx_n": x * self.gain}


def fake_loss(pred, noise, speech, cplx, logmag, **kwargs):
    factor = {"legacy": 1., "residual": 2., "off": 0.5}[kwargs["sp_bin_mode"]]
    return ((pred - noise).square().mean() * factor, dict(clean_count=3, clean_raw=51.0, clean_clamped=True))


def fake_evaluate(model, arch, data, output_path):
    from types import SimpleNamespace
    Path(output_path).write_text("test\n1\n")
    return SimpleNamespace(attrs={"inference_sec_per_min": 1.0})


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp)
        (self.root / "data").mkdir()
        (self.root / "data/panel.csv").write_text("scene_id\nA\n")
        for split in ("train", "val"):
            x = np.arange(19 * 32, dtype=np.float32).reshape(19, 32) / 1000
            np.savez(self.root / "data" / f"{split}.npz", input=x, speech=x / 3, noise=x / 2)
            (self.root / "data" / f"{split}_meta.json").write_text(json.dumps([{}] * 19))
        self.enterContext(patch.object(worker, "build_model", side_effect=lambda *a, **kw: Tiny()))
        self.enterContext(patch.object(worker, "forward_model", side_effect=lambda model, arch, x: model(x)))
        self.enterContext(patch.object(worker, "compute_noise_loss", side_effect=fake_loss))
        self.enterContext(patch.object(worker, "_validate_panel"))
        self.enterContext(patch("src.laptop_eval.evaluate", side_effect=fake_evaluate))

    def run_epoch(self, arm, **kw):
        return worker.run(self.root, arm, seed=45, epochs=3, threads=1, steps=0, **kw)

    def freeze_study(self, job, **extra):
        (self.root / "data/experiment.json").write_text(json.dumps(dict(job=job, seed=45, mode="off")))
        files = {Path(k).as_posix():v for k,v in worker._identity(self.root).items()}
        files["data/experiment.json"] = worker._hash_file(self.root / "data/experiment.json")
        (self.root / "frozen.json").write_text(json.dumps(dict(provenance=dict(files=files), **extra)))

    def test_init_and_resume(self):
        p = self.root / "initial.pt"
        torch.save(dict(state_dict=dict(gain=torch.tensor(9.))), p)
        self.freeze_study("init", exp11c_sha256=worker._hash_file(p))
        for arm in ("scratch", "exp11c"):
            self.assertEqual(self.run_epoch(arm), 0)
        ck = torch.load(self.root / "exp11c_s45/epoch_001.pt", weights_only=True)
        self.assertGreater(ck["model"]["gain"].item(), 8.)
        self.assertEqual(ck["config"]["mode"], "off")
        self.assertEqual(self.run_epoch("exp11c"), 0)

    def test_refresh_only_after_first_epoch(self):
        p = self.root / "refresh/2.npz"
        p.parent.mkdir()
        x = np.ones((19,32), np.float32)
        np.savez(p, input=x, speech=x, noise=x, metadata=json.dumps([{}]*19))
        self.freeze_study("mixtures", mixtures={"2":worker._hash_file(p)})
        for arm in ("fixed", "refresh"):
            for epoch in (1,2):
                self.assertEqual(self.run_epoch(arm), 0)
        for epoch in (1,2):
            a,b = [json.loads((self.root/f"{arm}_s45/epoch_{epoch:03d}.json").read_text())
                   for arm in ("fixed", "refresh")]
            self.assertEqual(a["batch_signature"], b["batch_signature"])
            self.assertEqual(a["train_seed"] == b["train_seed"], epoch == 1)

    def test_paired_order_resume_and_identity_guard(self):
        self.assertEqual(self.run_epoch("R1"), 0)
        self.assertEqual(self.run_epoch("R2"), 0)
        one = json.loads((self.root / "R1_s45/epoch_001.json").read_text())
        self.assertEqual(one["clean_steps"], [
            dict(step=i+1, clean_count=3, clean_raw=51.0, clean_clamped=True)
            for i in range(one["batches"])])
        two = json.loads((self.root / "R2_s45/epoch_001.json").read_text())
        self.assertEqual(one["batch_signature"], two["batch_signature"])
        self.assertEqual(one["batches"], 2)
        self.assertEqual(self.run_epoch("R1"), 0)
        self.assertEqual(self.run_epoch("R2"), 0)
        one = json.loads((self.root / "R1_s45/epoch_002.json").read_text())
        two = json.loads((self.root / "R2_s45/epoch_002.json").read_text())
        self.assertEqual(one["batch_signature"], two["batch_signature"])
        self.assertLess(one["learning_rate"], 0.0015)
        path = self.root / "data/train_meta.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "data changed"):
            self.run_epoch("R1")

    def test_expired_deadline_does_not_create_run(self):
        self.assertEqual(self.run_epoch("R1", deadline=time.time() - 1), 42)
        self.assertFalse((self.root / "R1_s45").exists())

    def test_interrupted_epoch_replays_identically(self):
        self.assertEqual(self.run_epoch("R1"), 0)
        with tempfile.TemporaryDirectory() as t:
            reference = Path(t)
            shutil.copytree(self.root / "data", reference / "data")
            self.assertEqual(worker.run(reference, "R1", epochs=3, threads=1), 0)
            self.assertEqual(worker.run(reference, "R1", epochs=3, threads=1), 0)

            def interrupted(model, arch, data, output):
                fake_evaluate(model, arch, data, output)
                worker._stop = True

            with patch("src.laptop_eval.evaluate", side_effect=interrupted):
                self.assertEqual(self.run_epoch("R1"), 42)
            self.assertFalse((self.root / "R1_s45/epoch_002.pt").exists())
            self.assertEqual(self.run_epoch("R1"), 0)
            a = torch.load(self.root / "R1_s45/epoch_002.pt", weights_only=True)
            b = torch.load(reference / "R1_s45/epoch_002.pt", weights_only=True)
            self.assertTrue(torch.equal(a["model"]["gain"], b["model"]["gain"]))
            self.assertEqual(a["batch_signature"], b["batch_signature"])


if __name__ == "__main__":
    unittest.main()
