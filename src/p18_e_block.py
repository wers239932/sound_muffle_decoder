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
    ("T03_v2", "t03_v2_experimental", "t03_v2_control"),
    ("R06_v2", "r06_v2_aux_layers", "r06_v2_control"),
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


def source_ids(frame):
    """ESC-50 fold-FreesoundID-take-class.wav; keep other names intact."""
    files = frame["src_file"]
    return files.str.extract(r"^\d+-(\d+)-", expand=False).fillna(files)


CACHE_IDS = {}


def load_thresholds() -> dict:
    """{system: thr} from every p18_*events_summary.csv."""
    CACHE_IDS.clear()
    thr = {}
    for path in sorted(METRICS.glob("p18_*events_summary*.csv")):
        df = pd.read_csv(path)
        if "system" in df.columns and "thr" in df.columns:
            for _, r in df.iterrows():
                name = str(r["system"])
                if name.startswith(("w_", "t03_v2_", "r06_v2_")):
                    digest = r.get("checkpoint_sha256")
                    if (not isinstance(digest, str) or len(digest) != 64
                            or any(c not in "0123456789abcdef" for c in digest)):
                        continue
                    CACHE_IDS[name] = digest
                thr[name] = float(r["thr"])
    return thr


def per_pair(name: str, thr: float) -> pd.DataFrame:
    _summary, pp, _diag, _neg = evaluate_system("val", name, thr, fn=_no_recompute, cache_id=CACHE_IDS.get(name), snapshot=True)
    return pp


def fp_per_clip(name: str, thr: float) -> pd.DataFrame:
    data, meta = load_split("val")
    outs = system_cache("val", name, data, fn=_no_recompute, cache_id=CACHE_IDS.get(name), snapshot=True)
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
    keys = ["src_category", "src_file", "lvl_db", "pair"]
    if not pp_a[keys].reset_index(drop=True).equals(pp_b[keys].reset_index(drop=True)):
        raise ValueError("Unpaired event panels")
    a = pp_a.reset_index(drop=True)
    a["src_file"] = source_ids(a)
    if a.groupby("src_file").src_category.nunique().max() > 1:
        raise ValueError("Source spans strata")
    delta = a.matched.astype(float) - pp_b.matched.to_numpy(dtype=float)
    # Sample entire recordings within each category, retaining both levels.
    groups = a.assign(delta=delta).groupby(keys[:3]).delta.agg(["sum", "size"])
    wide = groups.unstack("lvl_db", fill_value=0)
    totals = np.zeros((N_BOOT, 2, len(LEVELS)))
    for _, block in wide.groupby(level=0):
        draws = rng.choice(len(block), (N_BOOT, len(block)), replace=True)
        for i, stat in enumerate(("sum", "size")):
            totals[:, i] += block[stat][list(LEVELS)].to_numpy()[draws].sum(axis=1)
    if (totals[:, 1] == 0).any():
        raise ValueError("Missing event level")
    diffs = 100 * (totals[:, 0] / totals[:, 1]).mean(axis=1)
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
    for label, exp_name, ctl_name in PAIRS + [
        (f"{arm}_vs_{base}", f"w_laptop_{arm}_s45_e21", f"w_ref_{base}")
        for arm in ("R1", "R2", "R3") for base in ("exp11c", "D1")
    ] + [
        (f"T09_v2_s{s}", f"w_t09_surgery_v2_s{s}", f"w_control_v2_s{s}")
        for s in (48, 49, 50)
    ]:
        if exp_name not in thr_map or ctl_name not in thr_map:
            print(
                f"{label}: skipped (no threshold for "
                f"{exp_name if exp_name not in thr_map else ctl_name})",
                flush=True,
            )
            continue
        if exp_name not in CACHE_IDS or ctl_name not in CACHE_IDS:
            print(f"{label}: skipped unverified legacy snapshot")
            continue
        if not np.isfinite([thr_map[exp_name], thr_map[ctl_name]]).all():
            print(f"{label}: skipped non-finite threshold")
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
        lo, hi = boot_recall_diff(pp_a, pp_b, np.random.default_rng(SEED))
        flo, fhi = boot_fp_diff(fp_a, fp_b, rng)
        rows.append(
            dict(
                pair=label,
                legacy_snapshot=exp_name not in CACHE_IDS or ctl_name not in CACHE_IDS,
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
                n_sources=source_ids(pp_a).nunique(),
            )
        )
        print(
            f"{label}: {exp_name} {ra:.2f}% vs {ctl_name} {rb:.2f}% "
            f"(diff {ra - rb:+.2f}, 95% CI [{lo:.2f}, {hi:.2f}], "
            f"{'НЕОПРЕДЕЛЁН' if lo <= 0 <= hi else 'значимо'})",
            flush=True,
        )
    if not rows:
        raise ValueError("No verified event pairs available")
    df = pd.DataFrame(rows)
    df.to_csv(METRICS / "p18_e_clustered.csv", index=False)
    print(df.to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--boot", action="store_true")
    p.add_argument("--frozen-only", action="store_true")
    a = p.parse_args()
    if a.frozen_only:
        df = pd.read_csv(METRICS / "p18_events_per_pair.csv")
        x, y = (df[df.system == name] for name in ("D1", "C1"))
        lo, hi = boot_recall_diff(x, y, np.random.default_rng(SEED))
        pd.DataFrame([dict(pair="D1_vs_C1", n_pairs=len(x), n_sources=source_ids(x).nunique(),
                           diff=mean_recall(x)-mean_recall(y), ci95_lo=lo, ci95_hi=hi,
                           seed=SEED, repeats=N_BOOT)]).to_csv(
            METRICS / "p18_frozen_clustered.csv", index=False)
        return
    if a.boot:
        cmd_bootstrap()
    else:
        cmd_bootstrap()


if __name__ == "__main__":
    main()
