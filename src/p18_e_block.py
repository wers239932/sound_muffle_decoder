"""Phase 18 block E: paired 95% bootstrap intervals for every pilot pair.

E5 of the plan: 2000 resamples, seed 1804, resampling the original files.
Pairs keep levels and positions together (whole pairs resampled) and are
stratified by source category; false positives are grouped by the source
negative scene. When the gain interval includes zero the conclusion is
explicitly called uncertain. Speaker/background reuse is reported.

System outputs are read from the phase-18 event cache (no recompute).

Commands:
  python -m src.p18_e_block            # bootstrap all available pairs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT
from .p18_events import (
    LEVELS,
    LENGTH,
    SR,
    detect_peaks,
    evaluate_system,
    load_split,
    system_cache,
)

METRICS = ROOT / "results" / "metrics"
N_BOOT = 2000
SEED = 1804

# (label, experimental, control) — pilot pairs and the frozen pair
PAIRS = [
    ("T03", "t03_experimental", "t03_control"),
    ("T02", "t02_residual", "t02_control"),
    ("T01", "t01_experimental", "t01_control"),
    ("T04", "t04_d1_triple", "t02_control"),
    ("T05", "t05_phase", "t02_control"),
    ("T06", "t06_dilated", "t02_control"),
    ("T07", "w_t07_cleanmix", "w_control"),
    ("T08", "w_t08_spikes", "w_control"),
    ("T09", "w_t09_surgery", "w_control"),
    ("T10", "t10_event", "t02_control"),
    ("T12", "t12_bgvoice", "t02_control"),
    ("frozen_D1_vs_C1", "D1", "C1"),
]


def _no_recompute(y):
    raise RuntimeError("unexpected recompute: outputs must be cached")


def load_thresholds() -> dict:
    """{system: thr} from every p18_*events_summary.csv."""
    thr = {}
    for path in sorted(METRICS.glob("p18_*events_summary*.csv")):
        df = pd.read_csv(path)
        if "system" in df.columns and "thr" in df.columns:
            for _, r in df.iterrows():
                thr[str(r["system"])] = float(r["thr"])
    return thr


def per_pair(name: str, thr: float) -> pd.DataFrame:
    _summary, pp, _diag, _neg = evaluate_system("val", name, thr, fn=_no_recompute)
    return pp


def fp_per_clip(name: str, thr: float) -> pd.DataFrame:
    data, meta = load_split("val")
    outs = system_cache("val", name, data, fn=_no_recompute)
    events = data["events"]
    rows = []
    for i, row in enumerate(meta["extra_negatives"]):
        dets, _ = detect_peaks(outs["extra"][i], events[row["tmpl_idx"]], thr)
        rows.append(
            dict(
                clip=i,
                src_file=row["speaker"],
                speech_only=row["speech_only"],
                n_det=len(dets),
            )
        )
    return pd.DataFrame(rows)


def mean_recall(pp: pd.DataFrame) -> float:
    return float(
        np.mean([100.0 * pp[pp["lvl_db"] == lvl]["matched"].mean() for lvl in LEVELS])
    )


def boot_recall_diff(pp_a, pp_b, rng) -> tuple[float, float]:
    cats = pp_a["src_category"].values
    by_cat = [np.flatnonzero(cats == c) for c in np.unique(cats)]
    diffs = []
    for _ in range(N_BOOT):
        sel = np.concatenate(
            [rng.choice(idx, len(idx), replace=True) for idx in by_cat]
        )
        diffs.append(mean_recall(pp_a.iloc[sel]) - mean_recall(pp_b.iloc[sel]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def boot_fp_diff(fp_a, fp_b, rng):
    """FP/min difference, resampling source negative scenes (src_file)."""
    per_clip_min = LENGTH / SR / 60.0
    files = np.array(sorted(set(fp_a["src_file"]) | set(fp_b["src_file"])))
    det_a = fp_a.groupby("src_file")["n_det"].sum()
    cnt_a = fp_a.groupby("src_file").size()
    det_b = fp_b.groupby("src_file")["n_det"].sum()
    cnt_b = fp_b.groupby("src_file").size()
    diffs = []
    for _ in range(N_BOOT):
        pick = rng.choice(files, len(files), replace=True)
        da = sum(det_a.get(f, 0) for f in pick)
        ca = sum(cnt_a.get(f, 0) for f in pick)
        db = sum(det_b.get(f, 0) for f in pick)
        cb = sum(cnt_b.get(f, 0) for f in pick)
        diffs.append((da / (ca * per_clip_min)) - (db / (cb * per_clip_min)))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def cmd_bootstrap():
    thr_map = load_thresholds()
    rng = np.random.default_rng(SEED)
    rows = []
    for label, exp_name, ctl_name in PAIRS:
        if exp_name not in thr_map or ctl_name not in thr_map:
            print(
                f"{label}: skipped (no threshold for "
                f"{exp_name if exp_name not in thr_map else ctl_name})",
                flush=True,
            )
            continue
        pp_a, pp_b = (
            per_pair(exp_name, thr_map[exp_name]),
            per_pair(ctl_name, thr_map[ctl_name]),
        )
        fp_a, fp_b = (
            fp_per_clip(exp_name, thr_map[exp_name]),
            fp_per_clip(ctl_name, thr_map[ctl_name]),
        )
        ra, rb = mean_recall(pp_a), mean_recall(pp_b)
        lo, hi = boot_recall_diff(pp_a, pp_b, rng)
        flo, fhi = boot_fp_diff(fp_a, fp_b, rng)
        rows.append(
            dict(
                pair=label,
                system=exp_name,
                control=ctl_name,
                recall_m12=round(
                    100.0 * pp_a[pp_a["lvl_db"] == LEVELS[0]]["matched"].mean(), 2
                ),
                recall_m20=round(
                    100.0 * pp_a[pp_a["lvl_db"] == LEVELS[1]]["matched"].mean(), 2
                ),
                mean_recall=round(ra, 3),
                control_mean_recall=round(rb, 3),
                diff=round(ra - rb, 3),
                ci95_lo=round(lo, 3),
                ci95_hi=round(hi, 3),
                fp_min=round(fp_a["n_det"].sum() / (len(fp_a) * LENGTH / SR / 60.0), 3),
                control_fp_min=round(
                    fp_b["n_det"].sum() / (len(fp_b) * LENGTH / SR / 60.0), 3
                ),
                fp_diff_ci95_lo=round(flo, 3),
                fp_diff_ci95_hi=round(fhi, 3),
                uncertain=bool(lo <= 0.0 <= hi),
                n_pairs=len(pp_a),
                speakers_reused=int(len(pp_a) - pp_a["src_file"].nunique()),
            )
        )
        print(
            f"{label}: {exp_name} {ra:.2f}% vs {ctl_name} {rb:.2f}% "
            f"(diff {ra - rb:+.2f}, 95% CI [{lo:.2f}, {hi:.2f}], "
            f"{'НЕОПРЕДЕЛЁН' if lo <= 0 <= hi else 'значимо'})",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "p18_e_bootstrap.csv", index=False)
    print(df.to_string(), flush=True)
    # speaker / background reuse descriptives
    pp = per_pair("D1", thr_map["D1"])
    print(
        f"val pairs: {len(pp)}, unique source files "
        f"{pp['src_file'].nunique()}, categories "
        f"{pp['src_category'].nunique()}; "
        f"speakers appearing in >1 pair: "
        f"{(pp['src_file'].value_counts() > 1).sum()}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boot", action="store_true")
    a = p.parse_args()
    if a.boot:
        cmd_bootstrap()
    else:
        cmd_bootstrap()


if __name__ == "__main__":
    main()
