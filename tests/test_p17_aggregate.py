"""Offline checks using only synthetic validation CSVs."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import p17_aggregate as agg


class AggregateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "metrics"
        paths = patch.multiple(agg, RUNS_DIR=self.folder, OUT_DIR=self.out)
        paths.start()
        self.addCleanup(paths.stop)

    def epoch(self, run, epoch, gain=0.0, gap=22.0, with_gap=True):
        data = []
        for i, kind in enumerate(agg.KINDS):
            data.append({
                "kind": kind, "bucket": "non_voice", "category": kind,
                "source_file": f"file{i}", "fg_index": i, "snr_db": 3,
                "rms_db": -20.0, "N%": 50 + gain, "S%": 3.0, "SDR": gain / 10,
                "Garb%": 47 - gain, "env_r": 0.7, "rms_vs_n_db": -1.0,
                "coef_n": 0.5, "proj_cross_pct": -1.0,
            })
        data.append(dict(kind="clean", bucket="clean", rms_db=-20 - gap,
                         clean_p95_20ms_db=-36.5, clean_max_20ms_db=-28.5))
        df = pd.DataFrame(data)
        if with_gap:
            df["clean_gap_db"] = gap
        path = self.folder / run / f"val_{epoch}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return path

    def test_gate_reference_and_gap_are_per_epoch_read_only(self):
        gate = "p17_gate_c1_s45"
        paths = [
            self.epoch(gate, 0, gain=1.5, with_gap=False),
            self.epoch(gate, 1, gain=2.5, gap=19.999999, with_gap=False),
            self.epoch(gate, 2, gain=2.5, gap=21, with_gap=False),
        ]
        with self.assertRaisesRegex(ValueError, "p17_base"):
            agg.collect(gate)
        paths.append(self.epoch("p17_base", 0))
        before = [p.read_bytes() for p in paths]
        rows = agg.collect(gate)
        self.assertFalse(rows[1]["dual_success"])
        self.assertTrue(rows[1]["transient_success"])
        self.assertEqual(agg.first_pass(rows)["epoch"], 2)
        self.assertEqual(rows[2]["clean_gap"], 21)
        self.assertEqual(rows[2]["varying_dN"], 2.5)
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_missing_or_nonfinite_values_cannot_pass(self):
        self.epoch("run", 0)
        path = self.epoch("run", 1, gain=3)
        df = pd.read_csv(path)
        for col, value in [("S%", np.nan), ("SDR", np.inf), ("clean_gap_db", np.nan)]:
            bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
            bad.loc[0, col] = value
            bad.to_csv(path, index=False)
            row = agg.collect("run")[1]
            self.assertFalse(row["admissible"])
            self.assertFalse(row["dual_success"])
            self.assertIn(col, row["reason"])
        df[df.kind != "varying"].to_csv(path, index=False)
        self.assertIn("missing varying", agg.collect("run")[1]["reason"])

    def test_table_precision_diagnostics_and_missing_seeds(self):
        self.epoch("p17_env45", 0)
        self.epoch("p17_env45", 1, gain=1.9999991)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            agg.cmd_table(["p17_env45", "p17_env46", "p17_env47"], "table.csv")
        self.assertIn("0/1 evaluated seeds passed, preliminary", stdout.getvalue())
        summary = pd.read_csv(self.out / "table_first_pass.csv")
        self.assertEqual(summary.status.tolist(), ["failed", "missing", "missing"])
        row = pd.read_csv(self.out / "table.csv").iloc[1]
        self.assertAlmostEqual(row.transient_dN, 1.9999991)
        self.assertFalse(row.dual_success)
        self.assertEqual(row.clean_rms, -42)
        self.assertEqual(row.clean_mean_p95_20ms_db, -36.5)
        self.assertEqual(row.clean_max_20ms_db, -28.5)
        self.assertEqual(row.transient_env_r, 0.7)
        self.assertEqual(row.varying_rms_vs_n, -1)
        self.assertAlmostEqual(row.ambient_Garb, 45.0000009)
        self.assertEqual(row.ambient_coef_n, 0.5)

    def test_mixed_summaries_skip_generated_csvs(self):
        folder = self.folder / "p17_scenes" / "eval_val"
        folder.mkdir(parents=True)
        df = pd.DataFrame([
            dict(kind="scene", family="A", subject="model", N_pct=51, S_pct=1.234567,
                 Garb_pct=47, SDR=0.5, env_r=0.4, frac_src2=11, coef_s=0.3,
                 proj_garb_pct=45, proj_cond=2e6, ill_conditioned=True, proj_cross_pct=-2),
            dict(kind="clean", family="clean", subject="model", clean_rms_db=-45,
                 clean_max_20ms_db=-30, clean_p95_20ms_db=-40),
        ])
        df.to_csv(folder / "model.csv", index=False)
        df.to_csv(folder / "all_subjects.csv", index=False)
        (folder / "summary_pivot.csv").write_text("")
        with redirect_stdout(io.StringIO()):
            agg.cmd_mixed_summary()
        summary = pd.read_csv(self.out / "p17_mixed_summary.csv", header=[0, 1], index_col=0)
        self.assertEqual(summary.loc["model", ("S_pct", "A")], 1.234567)
        p = pd.read_csv(self.out / "p17_mixed_projection.csv").iloc[0]
        self.assertEqual(p.n_ill_conditioned, 1)
        self.assertEqual(p.proj_cross_pct, -2)
        self.assertEqual(p.proj_garb_pct, 45)
        clean = pd.read_csv(self.out / "p17_mixed_clean.csv").iloc[0]
        self.assertEqual(clean.median_clean_rms_db, -45)
        self.assertEqual(clean.clean_max_20ms_db, -30)

    def test_bootstrap_output_and_incomplete_pairing(self):
        self.epoch("run", 0)
        path = self.epoch("run", 1, gain=2.123456)
        argv = ["agg", "--bootstrap", "run:0", "run:1"]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            agg.main()
        result = pd.read_csv(self.out / "p17_bootstrap.csv")
        self.assertEqual(len(result), 6)
        self.assertAlmostEqual(result.iloc[0]["mean"], 2.123456)
        pd.read_csv(path).iloc[1:].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "different sets"):
            agg.paired_deltas("run", 0, "run", 1)


if __name__ == "__main__":
    unittest.main()
