import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from src.b17_clean import clean_guard
from src import b17_resume_queue as queue, b17_sparse_colab as stage
from src.b17_colab import resume_point


class Safety(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        (self.home/"bundle.sha256").write_text("test")

    def test_corrupt(self):
        (self.home/"step-000975.zip").write_bytes(b"broken")
        (self.home/"step-000975.sha256").write_text("bad")
        with self.assertRaises(ValueError):
            resume_point(self.home, "test", "A", 45, 1250)
        with patch("src.b17_colab.check", return_value={}) as check:
            (self.home/"step-000950.zip").touch()
            (self.home/"step-000950.sha256").write_text("ok")
            check.side_effect = [ValueError("bad"), {}]
            self.assertEqual(resume_point(self.home, "test", "A", 45, 1250)[0], 950)

    def test_missing_panel(self):
        (self.home/"step-000975.zip").touch()
        (self.home/"step-000975.sha256").write_text("test")
        with patch("src.b17_colab.check", side_effect=FileNotFoundError("val_meta.json")):
            with self.assertRaises(FileNotFoundError):
                resume_point(self.home, "test", "A", 45, 1250)

    def test_queue(self):
        with patch.object(queue, "HOME", self.home), patch.object(queue, "resume_point") as point, \
                patch.object(queue, "wait_idle") as idle, patch.object(stage, "run") as sparse, \
                patch.object(queue, "finish") as full:
            point.side_effect = lambda f, d, a, s, t: (t,)
            queue.main()
            idle.assert_not_called()
            full.assert_not_called()
            point.side_effect = lambda f, d, a, s, t: (0 if a == "B" else t,)
            queue.main()
            idle.assert_called_once()
            full.assert_called_once_with(0)
            sparse.assert_not_called()

    def test_sparse_done(self):
        with patch.object(stage, "HOME", self.home), patch.object(stage, "resume_point") as point, \
                patch.object(stage, "build") as build, patch.object(stage, "Operator") as operator:
            point.side_effect = lambda f, d, a, s, t: (t, None, {})
            stage.run()
            build.assert_not_called()
            operator.assert_not_called()

    def test_clean(self):
        root = Path(__file__).resolve().parents[1]/"results/metrics"
        base = pd.read_csv(root/"b17_windows_30k/exp11c/voice.csv")
        cur = pd.read_csv(root/"b17_colab_A_s45/CPU_625/voice.csv")
        info, worst = clean_guard(base, cur.iloc[::-1])
        self.assertFalse(info["v4_clean_pass"])
        self.assertEqual(worst.iloc[0].scene, "v4/val/12")
        self.assertAlmostEqual(worst.iloc[0].delta_db, 27.87362, places=4)
        self.assertTrue(clean_guard(base, base)[0]["v4_clean_pass"])
        cur.loc[cur.group == "v4_clean", "input_sha256"] = "other"
        with self.assertRaises(ValueError):
            clean_guard(base, cur)
