import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src import p17_aggregate as agg
from src.p18_panel_guard import identities, validate_panel, validation_panel, attach_panel


class PanelTests(unittest.TestCase):
    def setUp(self):
        x = np.array([[1, -1], [2, -2], [3, -3], [4, -4]], dtype="float32")
        m = [
            dict(
                group=k,
                category=k,
                source_file="" if k == "clean" else "file" + k,
                fg_index=i,
                speaker="s1",
                snr_db=6.0,
            )
            for i, k in enumerate(["ambient", "transient", "varying", "clean"])
        ]
        self.df = identities(["A", "B", "C", "D"], m, x, x / 3, x * 2 / 3)
        self.data = dict(meta=[dict(row, scene_id=uid) for row, uid in zip(m, "ABCD")],
                         input=x, speech=x / 3, noise=x * 2 / 3)

    def test_writer_detects_changed_clean_input(self):
        frame = self.df.iloc[:, 1:7].copy()
        attach_panel(frame, validation_panel(self.data), self.df)
        self.data["input"][-1, 0] += 1
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            attach_panel(frame, validation_panel(self.data), self.df)

    def test_gate_writes_frozen_reference_and_checks_resume(self):
        from src import p17_gate as gate

        rng = np.random.default_rng(20)
        speech, noise = rng.normal(0, .02, (2, 4, 32000)).astype("float32")
        noise[-1] = 0
        for row in self.data["meta"]:
            clean = row["group"] == "clean"
            row["class"] = "clean" if clean else "esc50_events"
            if clean:
                row["snr_db"] = 100.
        pred = noise + .005 * speech
        self.data.update(input=speech + noise, speech=speech, noise=noise,
                         base=pred, env42=pred, c3=pred, cache_key="a" * 64)
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(gate, "RUNS", Path(t)),
            patch.object(agg, "RUNS_DIR", Path(t)),
            patch.object(gate, "Experts"),
            patch.object(gate, "expert_cache", return_value=self.data),
            patch.dict(gate.os.environ, SMD_P18_STRICT_CACHE=t),
        ):
            manifest = validation_panel(self.data)
            path = Path(t) / "frozen.csv"
            manifest.to_csv(path, index=False)
            gate.cmd_train("c1", 45, 0, None, False, panel_manifest=path)
            run = "p17_gate_c1_s45"
            for name in ("reference.csv", "panel.csv", "val_0.csv"):
                validate_panel(manifest, pd.read_csv(Path(t) / run / name))
            self.assertIn("transient_dN", agg.collect(run, manifest)[0])
            self.data["input"][0, 0] += .01
            with self.assertRaisesRegex(ValueError, "input_sha256"):
                gate.cmd_train("c1", 45, 0, None, True)

    def test_gate_local_reference_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as t, patch.object(agg, "RUNS_DIR", Path(t)):
            run = "p17_gate_test"
            folder = Path(t) / run
            folder.mkdir()
            frame = self.df.assign(bucket=["non_voice"] * 3 + ["clean"],
                                   rms_db=[-40] * 3 + [-64])
            for key in ["N%", "S%", "SDR", "Garb%", "env_r", "rms_vs_n_db"]:
                frame[key] = 1.0
            frame.to_csv(folder / "reference.csv", index=False)
            frame.to_csv(folder / "val_0.csv", index=False)
            self.assertTrue(agg.collect(run, self.df)[0]["admissible"])
            frame.loc[3, "target_sha256"] = "a" * 64
            frame.to_csv(folder / "val_1.csv", index=False)
            with self.assertRaisesRegex(ValueError, "target_sha256"):
                agg.paired_deltas(run, 0, run, 1, self.df)

    def test_reorder_ok(self):
        validate_panel(self.df, self.df.sample(frac=1, random_state=4))

    def test_missing_duplicate_or_absent_fields(self):
        for bad in (
            self.df.iloc[:-1],
            self.df.iloc[[0, 0, 2, 3]],
            self.df.drop(columns=["scene_id"]),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                validate_panel(self.df, bad)

    def test_changed_meta_or_waveform_identity(self):
        for k, v in [
            ("input_sha256", "0" * 64),
            ("speech_sha256", "1" * 64),
            ("target_sha256", "2" * 64),
            ("speaker", "other"),
            ("snr_db", -3.0),
        ]:
            b = self.df.copy()
            b.loc[0, k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate_panel(self.df, b)

    def test_duplicate_same_count_cannot_win(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(agg, "RUNS_DIR", new=Path(t)),
        ):
            r = Path(t) / "run"
            r.mkdir()
            b = self.df.copy()
            b["bucket"] = ["non_voice"] * 3 + ["clean"]
            b["rms_db"] = [-40] * 3 + [-64]
            b["clean_gap_db"] = 24.0
            for k in ["N%", "S%", "SDR", "Garb%", "env_r", "rms_vs_n_db"]:
                b[k] = 1.0
            b.to_csv(r / "val_0.csv", index=False)
            b = b.iloc[[0, 1, 1, 3]].copy()
            b.to_csv(r / "val_1.csv", index=False)
            rows = agg.collect("run", panel_manifest=self.df)
            assert (
                rows[-1]["reason"].startswith("invalid:")
                and not rows[-1]["dual_success"]
            )
