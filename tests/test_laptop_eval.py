import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import laptop_eval
from src.p18_panel_guard import validation_panel


class LaptopEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "data").mkdir()
        self.data = dict(input=np.arange(16, dtype=np.float32).reshape(4, 4),
                         speech=np.ones((4, 4), dtype=np.float32),
                         noise=np.full((4, 4), 2, dtype=np.float32),
                         meta=[dict(scene_id=f"s{i}", group=kind, category=kind,
                                    source_file="" if kind == "clean" else f"{kind}.wav",
                                    fg_index=i, speaker="speaker", snr_db=100 if kind == "clean" else 6,
                                    **{"class": "clean" if kind == "clean" else "esc50_events"})
                               for i, kind in enumerate(("ambient", "transient", "varying", "clean"))])
        validation_panel(self.data).to_csv(self.root / "data" / "panel.csv", index=False)

    def fake_metrics(self, *args, **kwargs):
        return pd.DataFrame(dict(clean_p95_20ms_db=[-60.] * 4, clean_max_20ms_db=[-50.] * 4, bucket=["non_voice"] * 3 + ["clean"], rms_db=[-40.] * 3 + [-64.],
                                 snr_db=[6.] * 3 + [100.], **{k: [1.] * 4 for k in ("N%", "S%", "SDR", "Garb%", "env_r", "rms_vs_n_db")}))

    def test_seed_summary_recomputes_flags_and_rejects_invalid_clips(self):
        from src.p19_clean_analysis import load_seed_summary
        with patch.object(laptop_eval, "predict_array", return_value=self.data["input"]), \
             patch.object(laptop_eval, "evaluate_predictions_df", side_effect=self.fake_metrics):
            frame = laptop_eval.evaluate(None, "single_gru", self.data, self.root / "baseline.csv")
        rows = []
        for arm in ("R1", "R2", "R3"):
            folder = self.root / f"{arm}_s46"
            folder.mkdir()
            for ep in range(1, 25):
                rows.append(dict(arm=arm, seed=46, epoch=ep, dual_success=True, guarded_success=True))
                stem = folder / f"epoch_{ep:03d}"
                stem.with_suffix(".csv").write_bytes((self.root / "baseline.csv").read_bytes())
                stem.with_suffix(".json").write_text(
                    '{"batches":45,"batch_signature":"x","mean_loss":1,"learning_rate":0.001,"elapsed_seconds":1}')
        pd.DataFrame(rows).to_csv(self.root / "summary.csv", index=False)
        result = load_seed_summary(46, self.root)
        self.assertFalse(result.dual_success.any())
        self.assertFalse(result.guarded_success.any())
        path = self.root / "R1_s46/epoch_001.csv"
        for invalid in (frame.assign(scene_id=["foreign", "s1", "s2", "s3"]), frame.drop(columns="N%")):
            invalid.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_seed_summary(46, self.root)
        rows[-1] = rows[0]
        pd.DataFrame(rows).to_csv(self.root / "summary.csv", index=False)
        with self.assertRaisesRegex(ValueError, "coverage"):
            load_seed_summary(46, self.root)

    def test_evaluation_rejects_changed_waveform_before_predict(self):
        path = self.root / "baseline.csv"
        with patch.object(laptop_eval, "predict_array", return_value=self.data["input"]) as predict, \
             patch.object(laptop_eval, "evaluate_predictions_df", side_effect=self.fake_metrics):
            laptop_eval.evaluate(None, "single_gru", self.data, path)
            self.assertTrue(path.is_file())
            self.data["noise"][3, 0] = 3
            with self.assertRaisesRegex(ValueError, "target_sha256"):
                laptop_eval.evaluate(None, "single_gru", self.data, path)
            self.assertEqual(predict.call_count, 1)

    def test_summary_waits_for_all_three_and_rejects_changed_identity(self):
        with patch.object(laptop_eval, "predict_array", return_value=self.data["input"]), \
             patch.object(laptop_eval, "evaluate_predictions_df", side_effect=self.fake_metrics):
            laptop_eval.evaluate(None, "single_gru", self.data, self.root / "baseline.csv")
            for arm in ("R1", "R2", "R3"):
                folder = self.root / f"{arm}_s45"
                folder.mkdir()
                laptop_eval.evaluate(None, "single_gru", self.data, folder / "epoch_001.csv")
                (folder / "epoch_001.json").write_text("{}")
                if arm != "R3":
                    (folder / "epoch_001.pt").touch()
            self.assertTrue(laptop_eval.summarize(self.root, 45).empty)
            (self.root / "R3_s45" / "epoch_001.pt").touch()
            self.assertEqual(len(laptop_eval.summarize(self.root, 45)), 3)
            path = self.root / "R3_s45" / "epoch_001.csv"
            frame = pd.read_csv(path)
            frame.loc[0, "input_sha256"] = "0" * 64
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "input_sha256"):
                laptop_eval.summarize(self.root, 45)


if __name__ == "__main__":
    unittest.main()
