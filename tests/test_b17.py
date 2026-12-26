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
                     clips={}, metrics={}, history=[dict(step=1, loss=1., lr=.001, grad=2., clean_raw=0., clean_count=0, clean_clamped=False, batch=hashlib.sha256(ids[0].tobytes()).hexdigest())])
        torch.save(state, self.home/"state.pt")
        for i in (1, 2):
            path = self.home/f"step-{i:06}.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("out/state.pt", (self.home/"state.pt").read_bytes() if i == 1 else b"bad")
            path.with_suffix(".sha256").write_text(ctl.sha(path))
        self.assertEqual(ctl.latest(self.home, "abc", "A", 45, 8, "cpu")[0], 1)
        self.assertEqual(ctl.latest(self.home, "abc", "B", 45, 8, "cpu")[0], 0)
        # Simulate a downloaded Linux block rejected by the old Windows controller.
        state["config"]["device"] = "cuda"
        state["gpu_rng"] = torch.get_rng_state()
        torch.save(state, self.home/"state.pt")
        folder = self.home/"partial"
        folder.mkdir()
        path = folder/"step-000001.partial"
        with zipfile.ZipFile(path, "w") as z:
            z.write(self.home/"state.pt", "out/state.pt")
        path.with_suffix(".check").write_text(ctl.sha(path))
        ctl.recover_partial(folder, "abc", "A", 45, 8)
        self.assertEqual(ctl.latest(folder, "abc", "A", 45, 8)[0], 1)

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

    def test_windows_linux_schedules_and_batches(self):
        for n in (1050, 10000):
            for steps in (8, 1250):
                ids = schedule(n, 45, steps)
                self.assertEqual(ids.dtype.str, "<i8")
                for dtype in ("<i4", "<i8"):
                    rng = np.random.default_rng(45)
                    order = np.concatenate([rng.permutation(np.arange(n, dtype=dtype))
                                            for _ in range((steps*16+n-1)//n)])
                    ref = order[:steps*16].reshape(steps, 16).astype("<i8")
                    self.assertEqual(ids.tobytes(), ref.tobytes())
                    self.assertEqual([hashlib.sha256(b.tobytes()).digest() for b in ids],
                                     [hashlib.sha256(b.tobytes()).digest() for b in ref])

    def test_nonfinite_decisions(self):
        for key, field in (("ambient", "N"), ("clean", "clean_max_20ms_db")):
            for value in (np.nan, np.inf, -np.inf, np.float32("nan")):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    ctl.decisions({}, {key: {field: value}})

    def test_freeze_detects_changed_plan_or_bytes(self):
        from src.b17_provenance import freeze
        f = self.home/"source"
        f.write_bytes(b"one")
        self.enterContext(patch("src.dataset.MANIFEST_PATH", f))
        pools = {k: {"train": [{"path": str(f)}]} for k in ("speech", "demand", "esc50")}
        pools["rirs"] = {"train": {"near": [], "far": []}}
        initial = freeze(self.home, pools, [("clean", 0)], [0], [])
        self.assertEqual(initial, freeze(self.home, pools, [("clean", 0)], [0], []))
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            freeze(self.home, pools, [("clean", 1)], [0], [])
        f.write_bytes(b"two")
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            freeze(self.home, pools, [("clean", 0)], [0], [])

    def test_panel_validation_and_gates(self):
        from src.b17_guard import NOISY, QUIET, EVENTS, SHIFTS, HITS, extended, verify_rows
        from copy import deepcopy
        rows, metrics = [], {}
        for group in (*NOISY, *QUIET, *EVENTS, "clean"):
            count = 48 if group == "clean" else 64
            data = dict(N=40., S=1., G=59., sdr=3., gain_error=.1, rms=-35.)
            if group == "clean":
                data = dict(rms=-60., clean_p95_20ms_db=-55., clean_max_20ms_db=-40.)
            if group in EVENTS:
                data = dict(gain=.9, gain_error=.1, event_sdr=1.)
            metrics[group] = dict(data, count=count)
            if group in NOISY:
                data.update({k+"_delta": 0. for k in SHIFTS})
            if group == "clean":
                metrics[group]["gap"] = 25.
            if group in EVENTS:
                data.update(template="t", fp_count=0, **{k: 0. for k in HITS})
                metrics[group].update(fp_per_min=0., **{k+"_hits": 0 for k in HITS})
            rows.extend(dict(data, scene=str(i), group=group) for i in range(count))
        metrics.update({k: dict(median=0., worst=0.) for k in SHIFTS})
        hist = dict(guarded_success=True, fp_budget_ok=True)
        self.assertTrue(extended(metrics, metrics, hist)["panel_pass"])
        for g, k in (("shift4", "worst"), ("quiet30", "sdr"), ("event-20", "event_sdr")):
            bad = deepcopy(metrics)
            bad[g][k] = -9.
            self.assertFalse(extended(metrics, bad, hist)["panel_pass"])
        ids = {(r["group"], r["scene"], r.get("template","")) for r in rows}
        with patch("src.b17_guard.identities", return_value=ids):
            verify_rows(rows, metrics)
            with self.assertRaises(ValueError):
                verify_rows(rows[1:]+[rows[1]], metrics)
            for field, value in (("scene", "foreign"), ("N", 0.), ("shift4_delta", np.nan)):
                with self.assertRaises(ValueError):
                    verify_rows([dict(rows[0], **{field: value})]+rows[1:], metrics)
