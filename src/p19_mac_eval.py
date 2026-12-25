"""Compare laptop and reference predictors on the same Mac panels, without training."""

import json

import numpy as np
import pandas as pd

from .laptop_eval import clean_guard, clean_levels
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p17_gate import load_set
from .p17_scenes import evaluate_subject, load_split
from .p18_panel_guard import (
    attach_panel,
    panel_diff,
    validate_metrics_cross,
    validation_panel,
)
from .p18_r03 import cmd_run as long_recordings
from .p18_shift import eval_shift

# The Windows pilot panel and the Mac rebuild use identical code, seeds and
# library versions, but the DSP chain picks platform-specific FFT/SIMD kernels,
# so waveform bytes diverge in the last bits. Scene identity must match
# exactly; data equivalence is confirmed through per-clip metrics of the
# frozen exp11c reference (snr_db is exact by construction).
CROSS_TOLERANCES = {
    "snr_db": 1e-9,
    "rms_db": 0.05,
    "N%": 0.05,
    "S%": 0.05,
    "SDR": 0.05,
    "Garb%": 0.05,
}


def compare(systems, thresholds, metrics):
    if set(systems) != set(thresholds) or "w_ref_exp11c" not in systems:
        raise ValueError("Missing reference or detector thresholds")
    data, meta = load_set("normal_val")
    # Old normal caches can predate scene_id. Derive the original identifier
    # only from source and foreground fields; waveform hashes are still mandatory.
    clean_slot = 0
    tagged = []
    for row in meta:
        source = row["source_file"]
        if row["group"] == "clean":
            source = f"clean-{clean_slot}"
            clean_slot += 1
        uid = f"normal-v1/val/{source}/fg-{row['fg_index']}"
        tagged.append(dict(row, scene_id=row.get("scene_id", uid)))
    panel = validation_panel(dict(data, meta=tagged))
    pilot = pd.read_csv(
        metrics / "laptop_s45_baseline.csv", float_precision="round_trip"
    )
    changed, digest_changed = panel_diff(pilot, panel)
    if changed:
        raise ValueError(f"scene identity differs from the Windows pilot: {changed}")
    audit = dict(
        digest_columns_diverged=digest_changed,
        reason="cross-platform float kernels (same code, seeds, numpy/scipy versions)",
        metric_tolerances=CROSS_TOLERANCES,
    )
    mixed, scenes = load_split("val")
    ordinary, mixed_rows, levels = [], [], {}
    for name, fn in systems.items():
        pred = fn(data["input"])
        if pred.shape != data["noise"].shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid normal predictions: {name}")
        frame = evaluate_predictions_df(
            pred,
            data["speech"],
            data["noise"],
            tagged,
            "specsub_soft",
            name,
            compute_stoi=False,
        )
        for key in ("category", "source_file", "fg_index", "speaker", "snr_db", "kind"):
            frame[key] = panel[key].to_numpy()
        for column in ("scene_id", *("input_sha256", "speech_sha256", "target_sha256")):
            frame[column] = panel[column].to_numpy()
        frame["clean_gap_db"] = clean_gap_from_df(frame)
        if name == "w_ref_exp11c":
            audit["exp11c_metric_diff"] = validate_metrics_cross(
                pilot, frame, CROSS_TOLERANCES
            )
        levels[name] = clean_levels(frame)
        ordinary.append(frame)
        pred = fn(mixed["input"])
        if pred.shape != mixed["noise"].shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid mixed predictions: {name}")
        mixed_rows.append(evaluate_subject(name, pred, mixed, scenes))
    if "exp11c_metric_diff" not in audit:
        raise ValueError("exp11c reference frame missing")
    (metrics / "p19_mac_panel_audit.json").write_text(json.dumps(audit, indent=2))
    pd.concat(ordinary).to_csv(metrics / "p19_mac_normal.csv", index=False)
    pd.concat(mixed_rows).to_csv(metrics / "p19_mac_mixed.csv", index=False)
    pd.DataFrame(
        [
            dict(system=k, **clean_guard(levels["w_ref_exp11c"], v))
            for k, v in levels.items()
        ]
    ).to_csv(metrics / "p19_mac_clean.csv", index=False)
    shifts = eval_shift(systems, thresholds, 1806, "laptop")
    shifts.to_csv(metrics / "p19_mac_shifts.csv", index=False)
    long_recordings(systems, thresholds, prefix="p19_mac_long")
