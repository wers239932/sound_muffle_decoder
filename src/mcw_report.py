"""Aggregate Mac clean-weight results: decision rows, epoch-21 comparisons
against M0 and exp11c, epochs 18-24 stability, clean-loss saturation, and
event/panel deltas. Produces the CSV tables referenced by
RUN_LOG_MAC_CLEAN_WEIGHT.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mcw_train import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "mac_clean_weight"
METRICS = ROOT / "results" / "metrics"
SEEDS = (45, 46, 47)
EPOCH = 21
STABILITY = range(18, 25)

KEY_METRICS = (
    "ambient_N",
    "ambient_S",
    "ambient_SDR",
    "transient_N",
    "transient_S",
    "transient_SDR",
    "varying_N",
    "varying_S",
    "varying_SDR",
    "clean_rms",
    "clean_mean_p95_20ms_db",
    "clean_max_20ms_db",
    "clean_gap",
    "delta_clean_rms",
    "delta_clean_mean_p95_20ms_db",
    "delta_clean_max_20ms_db",
)


def load_summary():
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            path = RUNS / variant / f"s{seed}" / "summary.csv"
            if path.exists():
                frame = pd.read_csv(path, float_precision="round_trip")
                rows.append(frame)
    if not rows:
        raise ValueError("no summaries found")
    return pd.concat(rows, ignore_index=True)


def epoch21_table(summary):
    sel = summary[summary["epoch"] == EPOCH].copy()
    base = sel[sel["arm"] == "M0"].set_index("seed")
    rows = []
    for _, r in sel.iterrows():
        row = dict(
            variant=r["arm"],
            seed=int(r["seed"]),
            guarded_success=bool(r["guarded_success"]),
            dual_success=bool(r["dual_success"]),
            clean_guard=bool(r["clean_guard"]),
            admissible=bool(r["admissible"]),
        )
        for m in KEY_METRICS:
            if m in r:
                row[m] = r[m]
        if r["arm"] != "M0" and r["seed"] in base.index:
            b = base.loc[r["seed"]]
            for m in (
                "transient_N",
                "transient_SDR",
                "varying_N",
                "varying_SDR",
                "ambient_N",
                "clean_rms",
                "clean_mean_p95_20ms_db",
                "clean_max_20ms_db",
            ):
                row[f"dM0_{m}"] = r[m] - b[m]
        rows.append(row)
    return pd.DataFrame(rows)


def stability_table(summary):
    sel = summary[summary["epoch"].isin(STABILITY)]
    rows = []
    for (arm, seed), grp in sel.groupby(["arm", "seed"]):
        rows.append(
            dict(
                variant=arm,
                seed=int(seed),
                epochs=f"{min(grp['epoch'])}-{max(grp['epoch'])}",
                n_epochs=len(grp),
                guarded_success=int(grp["guarded_success"].sum()),
                dual_success=int(grp["dual_success"].sum()),
                clean_guard=int(grp["clean_guard"].sum()),
                transient_N_mean=float(grp["transient_N"].mean()),
                transient_N_min=float(grp["transient_N"].min()),
                varying_N_mean=float(grp["varying_N"].mean()),
                ambient_S_max=float(grp["ambient_S"].max()),
                transient_S_max=float(grp["transient_S"].max()),
                clean_rms_mean=float(grp["clean_rms"].mean()),
                clean_rms_max=float(grp["clean_rms"].max()),
                clean_max20_max=float(grp["clean_max_20ms_db"].max()),
            )
        )
    return pd.DataFrame(rows)


def saturation_table():
    path = METRICS / "mcw_clean_loss_stats.csv"
    if not path.exists():
        return pd.DataFrame()
    stats = pd.read_csv(path)
    rows = []
    for (variant, seed), grp in stats.groupby(["variant", "seed"]):
        full = grp[grp["epoch"] <= 24]
        with_clean = full[full["clean_steps_with_clean"] > 0]
        rows.append(
            dict(
                variant=variant,
                seed=int(seed),
                w_clean=VARIANTS[variant]["w_clean"],
                epochs=len(full),
                empty_clean_batches_total=int(full["empty_clean_batches"].sum()),
                clean_raw_max=float(full["clean_raw_max"].max()),
                clean_raw_median_e1=float(
                    full[full["epoch"] == 1]["clean_raw_median"].iloc[0]
                ),
                clean_raw_median_e21=float(
                    full[full["epoch"] == EPOCH]["clean_raw_median"].iloc[0]
                ),
                clean_raw_p95_max=float(full["clean_raw_p95"].max()),
                saturated_steps_total=int(full["saturated_steps"].sum()),
                saturated_share_max=float(full["saturated_share"].max()),
                clean_weighted_median_e21=float(
                    (
                        full[full["epoch"] == EPOCH]["clean_raw_median"]
                        * VARIANTS[variant]["w_clean"]
                    ).iloc[0]
                ),
            )
        )
    return pd.DataFrame(rows)


def events_deltas():
    path = METRICS / "mcw_events_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    ev = pd.read_csv(path)
    ev["variant"] = ev["system"].str.extract(r"w_(M\d)_s\d+_e21")
    ev["seed"] = ev["system"].str.extract(r"w_M\d_s(\d+)_e21").astype(float)
    ref = ev[ev["system"] == "w_ref_exp11c"].iloc[0]
    rows = []
    for _, r in ev.iterrows():
        row = dict(system=r["system"])
        for m in (
            "thr",
            "val_fp_min",
            "recall_m12",
            "recall_m20",
            "mean_recall",
            "sdr_add_median",
            "err_out_median_db",
            "neg_S_median",
            "neg_SDR_median",
            "clean_p95_db",
            "clean_max_db",
        ):
            if m in r and pd.notna(r[m]):
                row[m] = r[m]
                row[f"dexp11c_{m}"] = r[m] - ref[m] if m != "thr" else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    if "variant" in out and out["variant"].notna().any():
        m0 = out[out["variant"] == "M0"].set_index("seed")
        for i, r in out.iterrows():
            if (
                pd.notna(r.get("seed"))
                and r["variant"] != "M0"
                and r["seed"] in m0.index
            ):
                b = m0.loc[r["seed"]]
                for m in (
                    "mean_recall",
                    "recall_m12",
                    "val_fp_min",
                    "sdr_add_median",
                    "clean_p95_db",
                    "clean_max_db",
                ):
                    if m in r and m in b:
                        out.loc[i, f"dM0_{m}"] = r[m] - b[m]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = p.parse_args()
    global SEEDS
    SEEDS = tuple(a.seeds)
    summary = load_summary()
    summary.to_csv(METRICS / "mcw_summary.csv", index=False)
    e21 = epoch21_table(summary)
    e21.to_csv(METRICS / "mcw_epoch21.csv", index=False)
    stab = stability_table(summary)
    stab.to_csv(METRICS / "mcw_stability.csv", index=False)
    sat = saturation_table()
    if not sat.empty:
        sat.to_csv(METRICS / "mcw_saturation.csv", index=False)
    ev = events_deltas()
    if not ev.empty:
        ev.to_csv(METRICS / "mcw_events_deltas.csv", index=False)
    print("epoch 21:")
    print(e21.to_string(index=False))
    print("\nstability 18-24:")
    print(stab.to_string(index=False))
    if not sat.empty:
        print("\nclean-loss saturation:")
        print(sat.to_string(index=False))


if __name__ == "__main__":
    main()
