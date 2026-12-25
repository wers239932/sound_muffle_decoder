import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import p19_train, p19_mac_eval
from src.laptop_eval import clean_guard, clean_levels, CLEAN_FIELDS
from src.p18_events import calibrate_threshold, system_cache
from src.p18_train import common_epoch


class GuardTests(unittest.TestCase):
    def test_independent_limits(self):
        ref = dict.fromkeys(CLEAN_FIELDS, -50.0)
        for key in ref:
            self.assertTrue(clean_guard(ref, dict(ref, **{key: -49.0}))["clean_guard"])
            self.assertFalse(
                clean_guard(ref, dict(ref, **{key: -48.99}))["clean_guard"]
            )
        df = pd.DataFrame(
            dict(
                bucket=["clean"] * 2,
                rms_db=[-60.0, -62.0],
                clean_p95_20ms_db=[-51.0, -55.0],
                clean_max_20ms_db=[-35.0, -21.0],
            )
        )
        self.assertEqual(list(clean_levels(df).values()), [-61.0, -53.0, -21.0])
        df.loc[0, "clean_max_20ms_db"] = np.nan
        with self.assertRaises(ValueError):
            clean_levels(df)

    def test_fingerprints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data"
            folder.mkdir()
            x = np.ones((1, 8), np.float32)
            for split in ("train", "val"):
                np.savez(folder / f"{split}.npz", input=x, noise=x, speech=x)
                (folder / f"{split}_meta.json").write_bytes(b'[{"a":1,"b":2}]\r\n')
            expected = p19_train.data_fingerprints(root)
            meta = folder / "train_meta.json"
            meta.write_bytes(b'[{"b":2,"a":1}]\n')
            self.assertEqual(expected, p19_train.data_fingerprints(root))
            meta.write_text('[{"b":2,"a":3}]')
            with self.assertRaisesRegex(ValueError, "train/meta"):
                p19_train.verify_study_data(root, expected)
            np.savez(folder / "train.npz", input=x * 2, noise=x, speech=x)
            with self.assertRaisesRegex(ValueError, "train/input"):
                p19_train.verify_study_data(root, expected)

    def test_common_horizon(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, count in (("control", 5), ("experimental", 3)):
                (root / tag).mkdir()
                for i in range(1, count + 1):
                    (root / tag / f"epoch_{i}.pt").touch()
            self.assertEqual(common_epoch(root)[0], 3)
            (root / "control/epoch_3.pt").unlink()
            with self.assertRaises(ValueError):
                common_epoch(root)

    def test_mac_budget(self):
        for name, target in (
            ("t03", "src.p18_train.cmd_t03"),
            ("t09", "src.p18_wfamily.cmd_repeat"),
            ("r06", "src.p18_r06.cmd_run"),
        ):
            with (
                patch(
                    "sys.argv",
                    ["p19", name, "--threads", "3", "--hours", "2", "--seed", "48"],
                ),
                patch("time.time", return_value=100),
                patch(target) as launch,
                patch("src.p18_train.cmd_t03_eval"),
            ):
                p19_train.main()
                self.assertEqual(
                    launch.call_args.kwargs, dict(threads=3, deadline=7300)
                )

    def test_detector_and_snapshot(self):
        self.assertEqual(
            calibrate_threshold([[(i, 0.4) for i in range(3)]], 1), (float("inf"), 0.0)
        )
        with self.assertRaisesRegex(ValueError, "legacy"):
            system_cache(
                "val", "old", dict(y_extra=np.zeros(1)), keys=("extra",), snapshot=True
            )

    def test_mac_comparison(self):
        m = p19_mac_eval
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dict.fromkeys(
                ("input", "speech", "noise"), np.ones((1, 16), np.float32)
            )
            meta = [
                dict(
                    group="clean",
                    source_file="",
                    fg_index=1,
                    speaker="a",
                    category="clean",
                    snr_db=100.0,
                    scene_id="normal-v1/val/clean-0/fg-1",
                )
            ]
            panel = m.validation_panel(dict(data, meta=meta))
            pilot = panel.copy()
            # the real laptop_s45_baseline.csv carries the frozen exp11c
            # per-clip metrics used for the cross-platform equivalence check
            for col, v in (
                ("rms_db", -60.0),
                ("N%", 50.0),
                ("S%", 2.0),
                ("SDR", 1.0),
                ("Garb%", 40.0),
            ):
                pilot[col] = v
            pilot.to_csv(root / "laptop_s45_baseline.csv", index=False)
            frame = pd.DataFrame(
                [
                    dict(
                        bucket="clean",
                        rms_db=-60.0,
                        clean_p95_20ms_db=-55.0,
                        clean_max_20ms_db=-33.0,
                        **{"N%": 50.0, "S%": 2.0, "SDR": 1.0, "Garb%": 40.0},
                    )
                ]
            )
            with (
                patch.object(m, "load_set", return_value=(data, meta)),
                patch.object(m, "load_split", return_value=(data, meta)),
                patch.object(m, "evaluate_predictions_df", return_value=frame),
                patch.object(m, "clean_gap_from_df", return_value=24.0),
                patch.object(m, "evaluate_subject", return_value=frame),
                patch.object(m, "eval_shift", return_value=frame) as shifts,
                patch.object(m, "long_recordings") as long,
            ):
                m.compare({"w_ref_exp11c": lambda x: x}, {"w_ref_exp11c": 0.3}, root)
                shifts.assert_called_once()
                long.assert_called_once()
                self.assertTrue((root / "p19_mac_clean.csv").exists())
