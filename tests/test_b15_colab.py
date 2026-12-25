import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from src.b15_colab import Colab, latest, operate, safe_balance, sha
from src.b15_report import compare


class TestOperator(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        bundle = self.home/"bundle.zip"
        bundle.write_bytes(b"fake")
        self.digest = sha(bundle)
        bundle.with_suffix(".sha256").write_text(self.digest)

    def test_account(self):
        self.assertTrue(safe_balance("Current balance: 0.00 compute units\nUsage rate: 0.08/hr"))
        for value in ("", "Current balance: 1.00 compute units", "API offline"):
            self.assertFalse(safe_balance(value))

    def test_failure_stops_only_own_vm(self):
        commands = []

        def call(c, name, *args):
            commands.append((c.name, name))
            return "Current balance: 0.00 compute units"

        with patch.object(Colab, "call", call), patch.object(Colab, "upload", side_effect=OSError):
            with self.assertRaises(OSError):
                operate(self.home, "smoke")
        self.assertEqual([cmd for _, cmd in commands], ["skill", "sessions", "usage", "new", "stop", "sessions"])
        self.assertEqual(len(set(s for s, _ in commands)), 1)
        self.assertFalse((self.home/"active.json").exists())

    def test_full_requires_smoke(self):
        with patch.object(Colab, "call") as call, self.assertRaises(RuntimeError):
            operate(self.home, "full")
        call.assert_not_called()

    def test_corrupt_tail(self):
        cfg = dict(seed=45, total=8, bundle=self.digest, device="cuda")
        for step in (4, 8):
            path = self.home/f"step-{step:06}.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("out/state.pt", b"ok")
                z.writestr("out/clips.json", "{}")
                z.writestr("out/status.json", json.dumps(dict(config=cfg, step=step,
                           metrics={"control_8": {}, "quiet_8": {}}, history=[{}]*step)))
            path.with_suffix(".sha256").write_text(sha(path))
        self.assertEqual(latest(self.home, 45, 8, self.digest)[0], 8)
        path.write_bytes(b"broken")
        self.assertEqual(latest(self.home, 45, 8, self.digest)[0], 4)
        self.assertEqual(latest(self.home, 46, 8, self.digest)[0], 0)

    def test_clean_guard(self):
        def panel(gain, clean):
            d = {f"quiet{k}": dict(sdr=gain, gain_error=1-gain, S=1) for k in (18,24,30,36)}
            d.update(clean=dict(rms=clean), transient=dict(sdr=0))
            for level in (-12, -20):
                d[f"event{level}"] = dict(gain_error=.2, fp_per_min=0)
            return d
        m = dict(baseline=panel(0, -60), control_8=panel(.1, -60), quiet_8=panel(.2, -59))
        self.assertTrue(compare(m, 8)["screen_pass"])
        m["quiet_8"]["clean"]["rms"] = -58.99
        self.assertFalse(compare(m, 8)["screen_pass"])
