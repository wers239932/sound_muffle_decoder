"""Evaluate saved laptop runs against one frozen validation panel."""

from __future__ import annotations

import argparse
import os
import time
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .exp9_two_stage_bgvoice import predict_array
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .p15_aggregate import KINDS, feasible, success
from .p17_aggregate import epoch_means
from .p18_panel_guard import attach_panel, validate_panel, validation_panel

ARMS = ("R1", "R2", "R3")


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temp = Path(stream.name)
            frame.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def evaluate(model, arch, data, output_path):
    """Evaluate a model, checking actual validation signals against the panel."""
    path = Path(output_path)
    root = path.parent if path.name == "baseline.csv" else path.parent.parent
    manifest = pd.read_csv(root / "data" / "panel.csv", float_precision="round_trip")
    panel = validation_panel(data)
    validate_panel(manifest, panel)
    start = time.perf_counter()
    pred = predict_array(model, arch, data["input"], batch_size=8)
    seconds = time.perf_counter() - start
    if pred.shape != data["input"].shape or not np.isfinite(pred).all():
        raise ValueError("invalid predictions")
    df = evaluate_predictions_df(pred, data["speech"], data["noise"], data["meta"],
                                 "specsub_soft", path.stem, compute_stoi=False)
    df["kind"] = [m["group"] for m in data["meta"]]
    for key in ("category", "source_file", "fg_index", "speaker"):
        df[key] = [m[key] for m in data["meta"]]
    df["clean_gap_db"] = clean_gap_from_df(df)
    attach_panel(df, panel, manifest)
    epoch_means(df)
    _atomic_csv(df, path)
    df.attrs["inference_sec_per_min"] = seconds * 60 * 16000 / data["input"].size
    return df


CLEAN_LIMIT_DB = 1.0
CLEAN_FIELDS = ("clean_rms", "clean_mean_p95_20ms_db", "clean_max_20ms_db")


def clean_levels(df):
    clean = df.loc[df["bucket"] == "clean"]
    cols = ["rms_db", "clean_p95_20ms_db", "clean_max_20ms_db"]
    if clean.empty or not set(cols).issubset(clean) or not np.isfinite(clean[cols].to_numpy(float)).all():
        raise ValueError("Missing or non-finite clean levels")
    return dict(zip(CLEAN_FIELDS, (clean.rms_db.mean(), clean.clean_p95_20ms_db.mean(),
                                   clean.clean_max_20ms_db.max())))


def clean_guard(reference, current):
    deltas = {f"delta_{k}": current[k] - reference[k] for k in CLEAN_FIELDS}
    failed = [k for k, v in deltas.items() if not np.isfinite(v) or v > CLEAN_LIMIT_DB]
    return dict(**current, **deltas, clean_guard=not failed, clean_reason=" ".join(failed))


def decision_row(panel, reference, base_levels, frame, arm, seed, epoch):
    validate_panel(panel, frame)
    current = epoch_means(frame)
    admissible, reason = feasible(reference, current)
    row = dict(arm=arm, seed=seed, epoch=epoch, admissible=admissible,
               reason=reason, clean_gap=current["clean_gap"],
               clean_rms=current["clean_rms"],
               clean_gap_drop=reference["clean_gap"] - current["clean_gap"])
    for kind in KINDS:
        for key, value in current[kind].items():
            row[f"{kind}_{key}"] = value
        row[f"{kind}_dN"] = current[kind]["N"] - reference[kind]["N"]
        row[f"{kind}_dSDR"] = current[kind]["SDR"] - reference[kind]["SDR"]
    row["transient_success"] = success(reference, current, "transient")
    row["varying_success"] = success(reference, current, "varying")
    row["dual_success"] = bool(admissible and row["transient_success"] and row["varying_success"])
    row.update(clean_guard(base_levels, clean_levels(frame)))
    row["guarded_success"] = row["dual_success"] and row["clean_guard"]
    return row


def summarize(root, seed):
    """Report only epochs completed by every arm, with diagnostics for partial epochs."""
    from .p19_train import arms
    branches = arms(root)
    root = Path(root)
    panel = pd.read_csv(root / "data" / "panel.csv", float_precision="round_trip")
    base = pd.read_csv(root / "baseline.csv", float_precision="round_trip")
    validate_panel(panel, base)
    reference = epoch_means(base)
    base_levels = clean_levels(base)
    complete = {}
    for arm in branches:
        folder = root / f"{arm}_s{seed}"
        epochs = set()
        for checkpoint in folder.glob("epoch_*.pt"):
            text = checkpoint.stem.removeprefix("epoch_")
            if text.isdecimal() and int(text) > 0:
                epoch = int(text)
                stem = f"epoch_{epoch:03d}"
                if checkpoint.stem == stem and (folder / f"{stem}.csv").is_file() and (folder / f"{stem}.json").is_file():
                    epochs.add(epoch)
        complete[arm] = epochs
    paired = set.intersection(*(complete[arm] for arm in branches))
    union = set.union(*(complete[arm] for arm in branches))
    rows = []
    for epoch in sorted(paired):
        for arm in branches:
            path = root / f"{arm}_s{seed}" / f"epoch_{epoch:03d}.csv"
            frame = pd.read_csv(path, float_precision="round_trip")
            row = decision_row(panel, reference, base_levels, frame, arm, seed, epoch)
            record = path.with_suffix(".json")
            if record.exists():
                timing = json.loads(record.read_text())
                for key in ("inference_sec_per_min", "parameters", "base_ch", "train_seed", "mode"):
                    if key in timing:
                        row[key] = timing[key]
            rows.append(row)
    # Keep column names even before the first matched epoch exists.
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["arm", "seed", "epoch", "admissible", "reason", "dual_success"])
    _atomic_csv(frame, root / "summary.csv")
    print(f"Matched epochs: {sorted(paired)}")
    for epoch in sorted(union - paired):
        missing = [arm for arm in branches if epoch not in complete[arm]]
        print(f"Incomplete epoch {epoch}: waiting for {', '.join(missing)}")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=45)
    args = parser.parse_args()
    summarize(args.root, args.seed)


if __name__ == "__main__":
    main()
