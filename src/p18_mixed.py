"""Phase 18 block B.3: mixed-scene evaluation of the frozen systems, written to
p18 paths so the phase-17 ``--eval`` outputs are never overwritten.

Systems: exp11c, env42@20, c3w512@10, D1 45@41, C1 45@3 and the C0 flux switch
(original train threshold). Evaluation reuses p17_scenes.load_split and
evaluate_subject unchanged; only the output location and the summary tables are
new. Six families are reported separately (32 scenes each) plus 16 clean clips;
src2 levels 0 and -6 dB are compared within each family.

Usage:
  python -m src.p18_mixed
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .exp11b_real_pit_and_asr import ROOT
from .p17_gate import Experts
from .p17_scenes import evaluate_subject, load_split, load_subject
from .p17_windows import flux_switch_out, flux_threshold

RUNS = ROOT / "runs" / "specsub_soft"
METRICS = ROOT / "results" / "metrics"
D1_CK = RUNS / "p17_env45c4" / "epoch_41.pt"
C1_CK = RUNS / "p17_gate_c1_s45" / "epoch_3.pt"
ENV42_CK = RUNS / "p15_env42" / "epoch_20.pt"
C3_CK = RUNS / "p16_c3w512" / "epoch_10.pt"

FAMILIES = (
    "ambient_bgspeech",
    "ambient_transient",
    "ambient_tr_bg",
    "ambient_varying",
    "varying_bgspeech",
    "varying_transient",
)


def load_flux_subject(va: dict) -> tuple[str, np.ndarray]:
    ex = Experts()
    thr = flux_threshold(ex)
    env = ex.env_out(va["input"])
    c3 = ex.c3_out(va["input"], va["base"])
    return "flux_switch", flux_switch_out(va["input"], env, c3, thr)


def main() -> int:
    torch.set_num_threads(min(6, torch.get_num_threads()))
    va, rows = load_split("val")
    subjects = [
        "base",
        f"env:{ENV42_CK}",
        f"corr:{C3_CK}",
        f"env:{D1_CK}",
        f"gate:{C1_CK}",
    ]
    frames = []
    out_dir = RUNS / "p18_mixed" / "eval_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in subjects:
        name, pred = load_subject(spec, va)
        assert np.isfinite(pred).all()
        df = evaluate_subject(name, pred, va, rows)
        df.to_csv(out_dir / f"{name.replace('@', '_at_')}.csv", index=False)
        frames.append(df)
        print(f"evaluated {name}", flush=True)
    name, pred = load_flux_subject(va)
    assert np.isfinite(pred).all()
    df = evaluate_subject(name, pred, va, rows)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    frames.append(df)
    print(f"evaluated {name}", flush=True)

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(out_dir / "all_subjects.csv", index=False)

    # --- per-family summary (scenes only) -------------------------------------
    sc = all_df[all_df["kind"] == "scene"]
    cols = [
        "N_pct",
        "S_pct",
        "SDR",
        "env_r",
        "Garb_pct",
        "rms_vs_n_db",
        "proj_garb_pct",
        "proj_cross_pct",
        "proj_balance_pct",
        "proj_cond",
        "ill_conditioned",
        "frac_src2",
        "coef_src2",
        "r_bgspeech",
        "ev_contrast_out_db",
        "ev_contrast_ref_db",
    ]
    have = [c for c in cols if c in sc.columns]
    summ = sc.groupby(["subject", "family"])[have].mean(numeric_only=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    summ.round(4).to_csv(METRICS / "p18_mixed_summary.csv")

    # --- src2 level comparison (0 vs -6 dB) ------------------------------------
    lv = (
        sc.groupby(["subject", "family", "lvl2_db"])[
            [
                "N_pct",
                "SDR",
                "frac_src2",
                "coef_src2",
                "r_bgspeech",
                "ev_contrast_out_db",
            ]
        ]
        .mean(numeric_only=True)
        .reset_index()
    )
    lv.round(4).to_csv(METRICS / "p18_mixed_src2_levels.csv", index=False)

    # --- clean clips (B.4 for the mixed set) -----------------------------------
    cl = all_df[all_df["kind"] == "clean"]
    clean_rows = []
    for subject, g in cl.groupby("subject"):
        clean_rows.append(
            dict(
                subject=subject,
                n=len(g),
                mean_clip_rms_db=float(g["clean_rms_db"].mean()),
                median_clip_rms_db=float(g["clean_rms_db"].median()),
                mean_clip_p95_db=float(g["clean_p95_20ms_db"].mean()),
                max_clip_p95_db=float(g["clean_p95_20ms_db"].max()),
                max_window_db=float(g["clean_max_20ms_db"].max()),
            )
        )
    pd.DataFrame(clean_rows).round(4).to_csv(
        METRICS / "p18_mixed_clean.csv", index=False
    )
    worst = cl.nlargest(5, "clean_p95_20ms_db")[
        ["subject", "clean_rms_db", "clean_p95_20ms_db", "clean_max_20ms_db"]
    ]
    worst.to_csv(METRICS / "p18_mixed_clean_worst5.csv", index=False)

    # two equal voices: ambiguity note (families with a second speech source)
    amb = sc[sc["family"].isin(["ambient_bgspeech", "varying_bgspeech"])]
    ambig = (
        amb.groupby("subject")[["frac_s", "frac_src2", "coef_s", "coef_src2"]]
        .mean(numeric_only=True)
        .round(4)
    )
    ambig.to_csv(METRICS / "p18_mixed_equal_voices.csv")

    print(summ.round(2).to_string())
    print(f"saved {METRICS / 'p18_mixed_summary.csv'} and companions")
    (out_dir / "meta.json").write_text(
        json.dumps(
            dict(
                subjects=[s for s in subjects] + ["flux_switch"],
                d1=str(D1_CK),
                c1=str(C1_CK),
                split="val",
                n_scenes=int(len(sc)),
                n_clean=int(len(cl) / 6),
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
