"""Phase 18 block B.1/B.2 aggregation: random-window and joint tables for the
frozen candidates (D1 45@41, C1 45@3, flux_switch), including C1-D1 differences,
comparisons against both specialists, admissibility per the phase-18 E rules,
and a cross-candidate identity check of the joint scenes (source files and
offsets must match for every candidate).

Usage:
  python -m src.p18_b_agg
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT

RUNS = ROOT / "runs" / "specsub_soft"
METRICS = ROOT / "results" / "metrics"
WIN_DIR = RUNS / "p17_random_windows"
JOINT_DIR = RUNS / "p17_window_joints_v2"
SEED = 1704
KINDS = ("ambient", "transient", "varying")


def load_windows(tag: str) -> dict[str, pd.DataFrame]:
    folder = WIN_DIR / f"{tag}_s{SEED}"
    out = {}
    for name in ("exp11c", "env42_at_20", "c3w512_at_10", tag.replace("@", "_at_")):
        p = folder / f"val_{name}.csv"
        if p.exists():
            out[name] = pd.read_csv(p)
    return out


def summ(df: pd.DataFrame) -> pd.DataFrame:
    noisy = df[df["kind"] != "clean"]
    return noisy.groupby("kind")[["N%", "SDR", "S%"]].mean()


def cmd_windows():
    rows = []
    tags = {
        "D1": "p17_env45c4@41",
        "C1": "p17_gate_c1_s45@3",
        "flux_switch": "flux_switch",
    }
    summaries = {}
    for label, tag in tags.items():
        dfs = load_windows(tag)
        cand_key = tag.replace("@", "_at_")
        s = {k: summ(v) for k, v in dfs.items()}
        summaries[label] = (s, cand_key, dfs)
    # cross-candidate C1 - D1
    for label, (s, cand_key, dfs) in summaries.items():
        row = dict(candidate=label)
        for kind in KINDS:
            row[f"{kind}_N"] = float(s[cand_key].loc[kind, "N%"])
            row[f"{kind}_SDR"] = float(s[cand_key].loc[kind, "SDR"])
            row[f"{kind}_S"] = float(s[cand_key].loc[kind, "S%"])
        for ref, key in (
            ("exp11c", "exp11c"),
            ("env42", "env42_at_20"),
            ("c3", "c3w512_at_10"),
        ):
            for kind in KINDS:
                row[f"d{ref}_{kind}_dN"] = float(
                    s[cand_key].loc[kind, "N%"] - s[key].loc[kind, "N%"]
                )
                row[f"d{ref}_{kind}_dSDR"] = float(
                    s[cand_key].loc[kind, "SDR"] - s[key].loc[kind, "SDR"]
                )
        if "D1" in summaries and "C1" in summaries:
            d1s = summaries["D1"][0]["p17_env45c4_at_41"]
            for kind in KINDS:
                row[f"c1_minus_d1_{kind}_dN"] = (
                    float(s[cand_key].loc[kind, "N%"] - d1s.loc[kind, "N%"])
                    if label == "C1"
                    else np.nan
                )
                row[f"c1_minus_d1_{kind}_dSDR"] = (
                    float(s[cand_key].loc[kind, "SDR"] - d1s.loc[kind, "SDR"])
                    if label == "C1"
                    else np.nan
                )
        # admissibility vs exp11c (E rules on active windows)
        admissible = all(
            row[f"dexp11c_{k}_dN"] >= -1.0
            and row[f"dexp11c_{k}_dSDR"] >= -0.1
            and row[f"{k}_S"] <= 5.0
            for k in KINDS
        )
        dual = all(
            row[f"dexp11c_{k}_dN"] >= +2.0 and row[f"dexp11c_{k}_dSDR"] >= +0.2
            for k in ("transient", "varying")
        )
        row["admissible"] = admissible
        row["dual_success"] = dual
        rows.append(row)
    df = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(METRICS / "p18_windows_summary.csv", index=False)
    print(df.round(2).to_string())
    # clean gap + empty windows per candidate
    meta_rows = []
    for label, tag in tags.items():
        folder = WIN_DIR / f"{tag}_s{SEED}"
        cand_key = tag.replace("@", "_at_")
        df_c = pd.read_csv(folder / f"val_{cand_key}.csv")
        noisy = df_c[df_c["kind"] != "clean"]["rms_db"]
        clean = df_c[df_c["kind"] == "clean"]["rms_db"]
        gap = float(noisy.mean() - clean.mean())
        try:
            ew = pd.read_csv(folder / "empty_windows.csv")
            med = float(ew[ew["model"] == tag]["rms_db"].median())
        except FileNotFoundError:
            med = np.nan
        meta_rows.append(
            dict(candidate=label, clean_gap_db=gap, empty_false_rms_db=med)
        )
    pd.DataFrame(meta_rows).round(4).to_csv(
        METRICS / "p18_windows_clean.csv", index=False
    )
    print(pd.DataFrame(meta_rows).round(2).to_string())


def cmd_joints():
    frames = {}
    for label, tag in (
        ("D1", "p17_env45c4@41"),
        ("C1", "p17_gate_c1_s45@3"),
        ("flux_switch", "flux_switch"),
    ):
        f = JOINT_DIR / f"{tag}_s{SEED + 1}" / "joints.csv"
        frames[label] = pd.read_csv(f)
    # identity: source files and offsets must match across candidates
    identity = []
    base = frames["D1"]
    for label, df in frames.items():
        if label == "D1":
            continue
        for col in (
            "clip",
            "source_file",
            "noise_start",
            "speech_file",
            "speech_start",
            "snr_db",
        ):
            if not (base[col].tolist() == df[col].tolist()):
                identity.append(f"{label}:{col} mismatch")
    print("joint identity across candidates:", "OK" if not identity else identity)
    rows = []
    for label, df in frames.items():
        for model in df["model"].unique():
            sub = df[df["model"] == model]
            for stitch in ("hard", "overlap_add"):
                s = sub[sub["stitch"] == stitch]
                rows.append(
                    dict(
                        candidate=label,
                        model=model,
                        stitch=stitch,
                        error_jump_median=float(s["error_jump"].median()),
                        error_jump_p95=float(s["error_jump"].quantile(0.95)),
                        control_jump_median=float(s["control_jump"].median()),
                        joint_error_rms_median=float(s["joint_error_rms"].median()),
                        control_error_rms_median=float(s["control_error_rms"].median()),
                        overlap_diff_rms_median=float(s["overlap_diff_rms"].median()),
                        N=float(s["N"].mean()),
                        SDR=float(s["SDR"].mean()),
                    )
                )
    out = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    out.round(6).to_csv(METRICS / "p18_joints_summary.csv", index=False)
    (METRICS / "p18_joints_identity.json").write_text(
        json.dumps(dict(identity_ok=not identity, problems=identity), indent=2)
    )
    print(out.round(5).to_string())


def main():
    cmd_windows()
    cmd_joints()


if __name__ == "__main__":
    main()
