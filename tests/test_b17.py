import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import b17_colab as ctl
from src.b17_train import schedule


class B17Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def test_complete_schedule(self):
        for n in (1050, 10000):
            ids = schedule(n, 45, 1250)
            self.assertEqual(ids.shape, (1250, 16))
            np.testing.assert_array_equal(ids, schedule(n, 45, 1250))
            for i in range(ids.size//n):
                np.testing.assert_array_equal(np.sort(ids.ravel()[i*n:(i+1)*n]), np.arange(n))

    def test_readable_zip_bad_state_falls_back(self):
        model = ctl.build_model(ctl.ARCH, base_ch=14)
        opt = torch.optim.AdamW(model.parameters())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        sched.step()
        ids = schedule(1050, 45, 8)
        cfg = dict(arm="A", seed=45, total=8, bundle="abc", width=14, size=1050,
                   device="cpu", order=hashlib.sha256(ids.tobytes()).hexdigest())
        state = dict(config=cfg, step=1, model=model.state_dict(), optim=opt.state_dict(),
                     scheduler=sched.state_dict(), rng=torch.get_rng_state(),
                     history=[dict(step=1, batch=hashlib.sha256(ids[0].tobytes()).hexdigest())])
        torch.save(state, self.home/"state.pt")
        for i in (1, 2):
            path = self.home/f"step-{i:06}.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("out/state.pt", (self.home/"state.pt").read_bytes() if i == 1 else b"bad")
            path.with_suffix(".sha256").write_text(ctl.sha(path))
        self.assertEqual(ctl.latest(self.home, "abc", "A", 45, 8, "cpu")[0], 1)
        self.assertEqual(ctl.latest(self.home, "abc", "B", 45, 8, "cpu")[0], 0)

    def test_operator_cleanup(self):
        bundle = self.home/"bundle.zip"
        with zipfile.ZipFile(bundle, "w") as z:
            z.writestr("initial.pt", b"mock")
        bundle.with_suffix(".sha256").write_text(ctl.sha(bundle))
        for idle in (False, True):
            seen = []

            def call(cmd, *args):
                seen.append(cmd)
                if cmd == "sessions":
                    return "No active sessions found" if idle else "busy"
                if cmd == "usage":
                    return "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
                return ""

            with patch.object(ctl.Operator, "call", side_effect=call), patch.object(
                    ctl.Operator, "upload", side_effect=RuntimeError("offline")):
                with self.assertRaises(RuntimeError):
                    ctl.operate(self.home, "run", 45)
            self.assertEqual(seen[:3], ["skill", "sessions", "usage"])
            self.assertEqual("new" in seen, idle)
            self.assertEqual("stop" in seen, idle)
            self.assertFalse((self.home/"active.json").exists())

    def test_clean_guard_and_fp_separate(self):
        m = {k: dict(N=45, S=1, sdr=2) for k in ("ambient", "varying", "transient")}
        m.update(clean=dict(rms=-60, gap=23, clean_p95_20ms_db=-55, clean_max_20ms_db=-25))
        for k in ("event-12", "event-20"):
            m[k] = dict(fp_per_min=2)
        candidate = {k: dict(v) for k, v in m.items()}
        for k in ("varying", "transient"):
            candidate[k].update(N=48, sdr=3)
        d = ctl.decisions(m, candidate)
        self.assertTrue(d["guarded_success"])
        self.assertFalse(d["fp_budget_ok"])
        candidate["clean"]["clean_max_20ms_db"] += 1.01
        self.assertFalse(ctl.decisions(m, candidate)["guarded_success"])
