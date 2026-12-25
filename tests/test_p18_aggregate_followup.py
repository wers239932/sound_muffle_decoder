"""Regression controls for the B01 aggregate follow-up; no audio or training."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from src import p17_aggregate as agg


class AggregateFollowup(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.out = self.root / "reports"
        self.out.mkdir()
        self.run = self.root / "run"
        self.run.mkdir()
        patches = patch.multiple(agg, RUNS_DIR=self.root, OUT_DIR=self.out)
        patches.start()
        self.addCleanup(patches.stop)

    def frame(self, actual_gap, saved_gap=None, gain=0.0):
        rows = []
        for k in agg.KINDS:
            rows.append(
                dict(
                    kind=k,
                    bucket="non_voice",
                    rms_db=-20.0,
                    **{
                        "N%": 40.0 + gain,
                        "S%": 2.0,
                        "SDR": gain / 10.0,
                        "Garb%": 58.0 - gain,
                        "env_r": 0.4,
                        "rms_vs_n_db": -10.0,
                    },
                )
            )
        rows.append(dict(kind="clean", bucket="clean", rms_db=-20.0 - actual_gap))
        df = pd.DataFrame(rows)
        if saved_gap is not None:
            df["clean_gap_db"] = saved_gap
        return df

    def save(self, epoch, df):
        p = self.run / f"val_{epoch}.csv"
        df.to_csv(p, index=False)
        return p

    def test_stale_high_gap_cannot_buy_success(self):
        self.save(0, self.frame(22.0, 22.0))
        trial = self.save(1, self.frame(18.0, 22.0, gain=3.0))
        original = trial.read_bytes()
        rows = agg.collect("run")
        self.assertIn("stale clean_gap_db", rows[-1]["reason"])
        self.assertFalse(rows[-1]["dual_success"])
        self.assertEqual(agg.run_status("run", rows)[0], "invalid")
        self.assertEqual(trial.read_bytes(), original)

    def test_correct_gap_and_legacy_missing_gap(self):
        for v in (None, 22.0, 22.0 + 5e-10):
            self.assertEqual(agg.epoch_means(self.frame(22.0, v))["clean_gap"], 22.0)

    def test_accepted_roundoff_never_inflates_threshold(self):
        self.save(0, self.frame(22.0, 22.0))
        self.save(1, self.frame(20.0 - 5e-10, 20.0, gain=3.0))
        r = agg.collect("run")[-1]
        self.assertFalse(r["dual_success"])
        self.assertLess(r["clean_gap"], 20.0)

    def test_stale_base_is_rejected(self):
        self.save(0, self.frame(17.0, 22.0))
        with self.assertRaisesRegex(
            ValueError, "invalid reference .*stale clean_gap_db"
        ):
            agg.collect("run")

    def test_existing_table_or_derived_summary_are_not_touched(self):
        for dest in ("table.csv", "table_first_pass.csv"):
            p = self.out / dest
            p.write_bytes(b"valuable existing report")
            with self.subTest(dest=dest), self.assertRaises(FileExistsError):
                agg.cmd_table(["run"], "table.csv", panel_manifest=pd.DataFrame())
            self.assertEqual(p.read_bytes(), b"valuable existing report")
            other = "table_first_pass.csv" if dest == "table.csv" else "table.csv"
            self.assertFalse((self.out / other).exists())
            p.unlink()

    def test_cli_stops_on_derived_collision_before_writing_table(self):
        manifest = self.root / "manifest.csv"
        manifest.write_text("id\n1\n")
        summary = self.out / "table_first_pass.csv"
        payload = b"important prior summary"
        summary.write_bytes(payload)
        with (
            patch(
                "sys.argv",
                [
                    "agg",
                    "--runs",
                    "run",
                    "--panel-manifest",
                    str(manifest),
                    "--out",
                    "table.csv",
                ],
            ),
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as stop,
        ):
            agg.main()
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("table_first_pass.csv", err.getvalue())
        self.assertEqual(summary.read_bytes(), payload)
        self.assertFalse((self.out / "table.csv").exists())

    def test_fresh_strict_table_creates_both_outputs(self):
        row = dict(run="run", epoch=0, reason="", admissible=True, dual_success=True)
        with (
            patch.object(agg, "collect", return_value=[row]),
            redirect_stdout(io.StringIO()),
        ):
            agg.cmd_table(["run"], "table.csv", panel_manifest=pd.DataFrame())
        self.assertTrue((self.out / "table.csv").exists())
        self.assertTrue((self.out / "table_first_pass.csv").exists())
        self.assertEqual(
            pd.read_csv(self.out / "table_first_pass.csv").status.iloc[0], "passed"
        )
