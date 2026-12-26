from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.p19_clean_analysis import (
    DECISION_METRICS,
    SR,
    aggregate_across_seeds,
    build_clean_summary_and_worst,
    build_epoch21_table,
    build_stability_table,
    clean_clip_diagnostics,
    compute_paired_diffs,
    export_clean_wav_examples,
    window20_rms_db,
)


def _synthetic_summary_df(seeds: tuple[int, ...] = (45, 46), epochs: tuple[int, ...] = tuple(range(1, 25))) -> pd.DataFrame:
    rows = []
    arm_offsets = {"R1": 0.0, "R2": 1.0, "R3": -0.5}
    for seed in seeds:
        for ep in epochs:
            for arm, off in arm_offsets.items():
                row = {
                    "arm": arm,
                    "mode": {"R1": "legacy", "R2": "residual", "R3": "off"}[arm],
                    "seed": seed,
                    "epoch": ep,
                    "admissible": True,
                    "dual_success": arm == "R1",
                    "clean_guard": ep < 5,
                    "guarded_success": False,
                    "reason": "",
                    "queue_wall_seconds": 3600.0,
                }
                for i, col in enumerate(DECISION_METRICS):
                    row[col] = float(seed * 0.1 + ep * 0.2 + off + i * 0.01)
                rows.append(row)
    return pd.DataFrame(rows)


class TestP19CleanAnalysis(unittest.TestCase):
    def test_window20_rms_db_constant_and_spike(self) -> None:
        t = np.arange(SR, dtype=np.float64) / SR
        sig = 0.01 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 100.0 * t)
        w = window20_rms_db(sig)
        self.assertEqual(len(w), 50)
        self.assertTrue(np.allclose(w, -40.0, atol=1e-4))

        spiky = np.full(16000, 0.001, dtype=np.float64)
        spiky[:320] = 0.1
        ws = window20_rms_db(spiky)
        self.assertAlmostEqual(float(np.median(ws)), -60.0, places=3)
        self.assertAlmostEqual(float(ws.max()), -20.0, places=3)

        tail = window20_rms_db(np.full(500, 0.1, dtype=np.float64))
        self.assertEqual(len(tail), 2)
        self.assertTrue(np.allclose(tail, -20.0, atol=1e-4))

        with self.assertRaises(ValueError):
            window20_rms_db(np.array([], dtype=np.float64))
        with self.assertRaises(ValueError):
            window20_rms_db(np.zeros((2, 320), dtype=np.float64))

    def test_clean_clip_diagnostics_active_silent_and_bands(self) -> None:
        t = np.arange(SR, dtype=np.float64) / SR
        speech = np.zeros(SR, dtype=np.float64)
        speech[: SR // 2] = 0.1 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 500.0 * t[: SR // 2])
        inp = 0.5 * speech

        pred_lo = 0.05 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 100.0 * t)
        d_lo = clean_clip_diagnostics(pred_lo, speech, inp, baseline_rms_db=-40.0)
        self.assertAlmostEqual(d_lo["speech_active_frac"], 0.5, places=3)
        self.assertGreater(d_lo["pred_lt150hz_frac"], 0.99)
        self.assertLess(d_lo["pred_gt2khz_frac"], 1e-4)
        self.assertAlmostEqual(d_lo["delta_vs_base_rms_db"], d_lo["out_rms_db"] - (-40.0), places=5)

        pred_hi = np.zeros(SR, dtype=np.float64)
        pred_hi[: SR // 2] = 0.04 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 4000.0 * t[: SR // 2])
        d_hi = clean_clip_diagnostics(pred_hi, speech, inp, baseline_rms_db=-60.0)
        self.assertGreater(d_hi["pred_gt2khz_frac"], 0.99)
        self.assertGreater(d_hi["act_win_rms_db"], d_hi["silent_win_rms_db"] + 30.0)

    def test_paired_diffs_and_seed_aggregation(self) -> None:
        df = _synthetic_summary_df(seeds=(45, 46), epochs=(21,))
        pairs = compute_paired_diffs(df)
        self.assertEqual(len(pairs), 6)  # 2 seeds * 3 comparisons
        r21_s45 = pairs[(pairs["seed"] == 45) & (pairs["comparison"] == "R2_minus_R1")].iloc[0]
        r31_s45 = pairs[(pairs["seed"] == 45) & (pairs["comparison"] == "R3_minus_R1")].iloc[0]
        self.assertAlmostEqual(r21_s45["transient_N"], 1.0, places=6)
        self.assertAlmostEqual(r31_s45["transient_N"], -0.5, places=6)

        agg = aggregate_across_seeds(df, ["arm", "mode"], ["transient_N", "clean_rms"])
        r1_mean = agg[(agg["arm"] == "R1") & (agg["stat"] == "mean")].iloc[0]
        r1_span = agg[(agg["arm"] == "R1") & (agg["stat"] == "span")].iloc[0]
        self.assertEqual(int(r1_mean["dual_success_passes"]), 2)
        self.assertAlmostEqual(r1_span["transient_N"], 0.1, places=6)

    def test_build_epoch21_and_stability_tables(self) -> None:
        df = _synthetic_summary_df(seeds=(45, 46), epochs=tuple(range(1, 25)))
        base_ref = {
            "row_type": "baseline",
            "arm": "exp11c",
            "mode": "baseline",
            "seed": 0,
            "epoch": 0,
            "admissible": True,
            "dual_success": False,
            "clean_guard": True,
            "guarded_success": False,
            **{m: 0.0 for m in DECISION_METRICS},
        }
        e21 = build_epoch21_table(df, base_ref)
        counts = e21["row_type"].value_counts().to_dict()
        self.assertEqual(counts["baseline"], 1)
        self.assertEqual(counts["arm_seed"], 6)
        self.assertEqual(counts["arm_agg"], 15)  # 3 arms * 5 stats
        self.assertEqual(counts["paired_seed"], 6)
        self.assertEqual(counts["paired_agg"], 15)  # 3 comparisons * 5 stats

        stab = build_stability_table(df)
        sc = stab["row_type"].value_counts().to_dict()
        self.assertEqual(sc["arm_seed_e18_24"], 30)  # 6 runs * 5 stats
        self.assertEqual(sc["arm_pooled_e18_24"], 15)
        self.assertEqual(sc["paired_pooled_e18_24"], 15)

    def test_build_clean_summary_and_worst(self) -> None:
        df = _synthetic_summary_df(seeds=(45,), epochs=tuple(range(1, 25)))
        n_clips = 12
        rng = np.random.default_rng(7)
        preds = {}
        rows = []
        for tag, arm, seed, ep, scale in (("exp11c", "exp11c", 0, 0, 0.001), ("R1_s45_e21", "R1", 45, 21, 0.01)):
            arr = rng.normal(0.0, scale, size=(n_clips, SR)).astype(np.float32)
            arr[0, :320] = 0.05 if arm == "R1" else 0.002
            preds[tag] = arr
            for i in range(n_clips):
                d = clean_clip_diagnostics(arr[i], np.zeros(SR, dtype=np.float32), np.zeros(SR, dtype=np.float32), baseline_rms_db=-60.0)
                d.update(
                    model_tag=tag,
                    arm=arm,
                    seed=seed,
                    epoch=ep,
                    scene_id=f"cl_{i}",
                    fg_index=100 + i,
                    speaker=f"spk_{i}",
                    base_rms_db=-60.0,
                    base_p95_20ms_db=-56.0,
                    base_max_20ms_db=-50.0,
                    delta_p95_20ms_db=d["win20_p95_db"] + 56.0,
                    delta_max_20ms_db=d["win20_max_db"] + 50.0,
                )
                rows.append(d)
        sat_df = pd.DataFrame([{"arm": "R1", "seed": 45, "epoch": 21, "train_clean_rms_mean_db": -64.0, "train_mode_sat_batches_gt50": 0}])
        summary, worst = build_clean_summary_and_worst(pd.DataFrame(rows), preds, df, sat_df)
        self.assertEqual(len(summary), 2)
        self.assertEqual(len(worst), 40)  # 2 models * (10 rms + 10 max20)
        r1_row = summary[summary["model_tag"] == "R1_s45_e21"].iloc[0]
        self.assertEqual(int(r1_row["overlap_top10_rms_with_R1_s45"]), 10)
        self.assertGreater(r1_row["frac_dRMS_gt10_pct"], 80.0)
        self.assertEqual(int(r1_row["train_sat_batches_gt50_checked"]), 0)

    def test_export_clean_wav_examples_preserves_common_scale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 16000
            t = np.arange(n, dtype=np.float32) / SR
            sp = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t), 0.1 * np.sin(2.0 * np.pi * 300.0 * t)], axis=0)
            inp = 0.5 * sp
            # Clip 0 (fg 101): R1 is 10x louder (+20 dB) than exp11c, and exceeds 1.0 peak to verify global scaling
            p_exp = np.stack([0.02 * np.sin(2.0 * np.pi * 100.0 * t), 0.01 * np.sin(2.0 * np.pi * 100.0 * t)], axis=0).astype(np.float32)
            p_r1 = np.stack([1.20 * np.sin(2.0 * np.pi * 100.0 * t), 0.05 * np.sin(2.0 * np.pi * 100.0 * t)], axis=0).astype(np.float32)

            val_npz = root / "val.npz"
            np.savez(val_npz, input=inp, speech=sp)
            meta = [
                {"group": "clean", "fg_index": 101, "speaker": "spkA", "scene_id": "cl_0"},
                {"group": "clean", "fg_index": 182, "speaker": "spkB", "scene_id": "cl_1"},
            ]
            meta_path = root / "val_meta.json"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")

            per_clip_rows = []
            for tag, arr in (("exp11c", p_exp), ("R1_s45_e21", p_r1)):
                for pos, fg in ((0, 101), (1, 182)):
                    rms = float(20.0 * np.log10(np.sqrt(np.mean(arr[pos] ** 2)) + 1e-8))
                    per_clip_rows.append(
                        {
                            "model_tag": tag,
                            "fg_index": fg,
                            "delta_vs_base_rms_db": rms + 60.0,
                            "out_rms_db": rms,
                            "win20_max_db": rms + 3.0,
                            "pred_lt150hz_frac": 0.9,
                            "pred_gt2khz_frac": 0.05,
                        }
                    )

            out_dir = root / "listening"
            manifest_path = export_clean_wav_examples(
                pd.DataFrame(per_clip_rows),
                {"exp11c": p_exp, "R1_s45_e21": p_r1},
                val_npz,
                meta_path,
                out_dir=out_dir,
                seed=45,
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(manifest["common_scale"], 0.98 / 1.20, places=3)

            cdir = out_dir / "fg_101_spkA"
            w_exp, sr_e = sf.read(cdir / "02_exp11c.wav")
            w_r1, sr_r = sf.read(cdir / "03_R1_s45_e21.wav")
            self.assertEqual(sr_e, SR)
            self.assertEqual(sr_r, SR)
            rms_exp = 20.0 * np.log10(np.sqrt(np.mean(w_exp ** 2)))
            rms_r1 = 20.0 * np.log10(np.sqrt(np.mean(w_r1 ** 2)))
            expected_diff = 20.0 * np.log10(1.20 / 0.02)
            self.assertAlmostEqual(float(rms_r1 - rms_exp), expected_diff, delta=0.1)


if __name__ == "__main__":
    unittest.main()
