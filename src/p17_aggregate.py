"""Phase 17 aggregation: decision tables per PLAN.md block E.

Collects every phase-17 run (A env seeds, C gate variants, D1 clean-weight
repeats), computes per-epoch group deltas vs frozen exp11c on the standard
val, admissibility + dual success (transient AND varying), the first passing
point per seed, series confirmation (>= 2 of 3 seeds), and paired per-file
bootstrap CIs. Also summarises the mixed-scene evaluation CSVs produced by
src.p17_scenes --eval.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT
from .metrics_extra import clean_gap_from_df
from .p15_aggregate import KINDS, bootstrap_ci, load_epoch, paired_deltas
from .p15_aggregate import group_means, feasible, success

RUNS_DIR = ROOT / "runs" / "specsub_soft"
OUT_DIR = ROOT / "results" / "metrics"

P17_RUNS = [
    "p17_env45",
    "p17_env46",
    "p17_env47",
    "p17_gate_c1_s45",
    "p17_gate_c1_s46",
    "p17_gate_c1_s47",
    "p17_gate_c2_s45",
    "p17_gate_c2_s46",
    "p17_gate_c2_s47",
    "p17_env45c4",
    "p17_env46c4",
    "p17_env47c4",
]


def dual_success(m0: dict, m1: dict) -> bool:
    return success(m0, m1, "transient") and success(m0, m1, "varying")


def collect(run: str) -> list[dict]:
    df0 = load_epoch(run, 0)
    if df0 is None:
        return []
    if run.startswith("p17_gate"):
        # gate runs' epoch 0 is the zero-init gate (= mean of experts), NOT
        # exp11c; the decision rule needs deltas vs frozen exp11c (p17_base
        # is the bit-exact epoch-0 copy of exp11c on the same val)
        base = load_epoch("p17_base", 0)
        if base is not None:
            df0 = base
    if "clean_gap_db" not in df0.columns:
        # gate-run CSVs lack the per-row column; inject the scalar gap
        for ep_path in sorted((RUNS_DIR / run).glob("val_*.csv")):
            dfe = pd.read_csv(ep_path)
            if "clean_gap_db" not in dfe.columns:
                dfe["clean_gap_db"] = clean_gap_from_df(dfe)
                dfe.to_csv(ep_path, index=False)
        df0 = load_epoch(run, 0)
        if run.startswith("p17_gate"):
            base = load_epoch("p17_base", 0)
            if base is not None:
                df0 = base
    m0 = group_means(df0)
    eps = sorted(
        int(p.stem.split("_")[1])
        for p in (RUNS_DIR / run).glob("val_*.csv")
        if p.stem.split("_")[1].isdigit()
    )
    rows = []
    for ep in eps:
        df = load_epoch(run, ep)
        if df is None:
            continue
        m1 = group_means(df)
        ok, reason = feasible(m0, m1)
        row = dict(run=run, epoch=ep, admissible=ok, reason=reason)
        for kind in KINDS:
            if kind in m1:
                row[f"{kind}_dN"] = m1[kind]["N"] - m0[kind]["N"]
                row[f"{kind}_dSDR"] = m1[kind]["SDR"] - m0[kind]["SDR"]
                row[f"{kind}_S"] = m1[kind]["S"]
                row[f"{kind}_N"] = m1[kind]["N"]
                row[f"{kind}_SDR"] = m1[kind]["SDR"]
        row["clean_gap"] = m1["clean_gap"]
        row["clean_rms"] = m1["clean_rms"]
        row["transient_success"] = success(m0, m1, "transient")
        row["varying_success"] = success(m0, m1, "varying")
        row["dual_success"] = dual_success(m0, m1)
        rows.append(row)
    return rows


def first_pass(rows: list[dict]) -> dict | None:
    """First admissible dual-success point of a run (rule E)."""
    for r in rows:
        if r["admissible"] and r["dual_success"]:
            return r
    return None


def cmd_table(runs: list[str], out: str):
    all_rows = []
    for run in runs:
        all_rows.extend(collect(run))
    if not all_rows:
        print("no data")
        return
    df = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        "run",
        "epoch",
        "admissible",
        "reason",
        "dual_success",
        "transient_success",
        "varying_success",
        "transient_dN",
        "transient_dSDR",
        "varying_dN",
        "varying_dSDR",
        "ambient_dN",
        "ambient_dSDR",
        "transient_S",
        "varying_S",
        "ambient_S",
        "clean_gap",
    ]
    cols = [c for c in cols if c in df.columns]
    df[cols].round(4).to_csv(OUT_DIR / out, index=False)
    print(df[cols].round(3).to_string(index=False))
    print(f"\nsaved {OUT_DIR / out}")

    # series confirmation per prefix group (A: p17_env4{5,6,7}, D1: ...c4, C: gate)
    print("\n=== first admissible dual-success point per run (rule E) ===")
    summary = []
    for run in runs:
        rows = [r for r in all_rows if r["run"] == run]
        fp = first_pass(rows)
        if fp:
            print(
                f"{run}: epoch {fp['epoch']} "
                f"t {fp['transient_dN']:+.2f}/{fp['transient_dSDR']:+.3f} "
                f"v {fp['varying_dN']:+.2f}/{fp['varying_dSDR']:+.3f} "
                f"gap {fp['clean_gap']:.2f}"
            )
            summary.append(
                dict(
                    run=run,
                    **{
                        k: fp[k]
                        for k in (
                            "epoch",
                            "transient_dN",
                            "transient_dSDR",
                            "varying_dN",
                            "varying_dSDR",
                            "clean_gap",
                        )
                    },
                )
            )
        else:
            n_ep = max((r["epoch"] for r in rows), default=0)
            print(f"{run}: NO passing point ({n_ep} epochs)")
            summary.append(dict(run=run, epoch=None))
    pd.DataFrame(summary).to_csv(
        OUT_DIR / out.replace(".csv", "_first_pass.csv"), index=False
    )

    for group, prefix in (
        ("A", "p17_env4"),
        ("D1", "p17_env4"),
        ("C1", "p17_gate_c1"),
        ("C2", "p17_gate_c2"),
    ):
        if group == "D1":
            members = [r for r in runs if r.startswith(prefix) and r.endswith("c4")]
        else:
            members = [r for r in runs if r.startswith(prefix) and not r.endswith("c4")]
        if not members:
            continue
        n_pass = sum(
            1 for m in members if first_pass([r for r in all_rows if r["run"] == m])
        )
        print(
            f"series {group}: {n_pass}/{len(members)} seeds confirmed ({', '.join(members)})"
        )
    return all_rows


def cmd_mixed_summary():
    """Summarise the mixed-val subject CSVs into one comparison table."""
    folder = RUNS_DIR / "p17_scenes" / "eval_val"
    frames = []
    for p in sorted(folder.glob("*.csv")):
        if p.name == "all_subjects.csv":
            continue
        df = pd.read_csv(p)
        frames.append(df)
    if not frames:
        print("no mixed eval data")
        return
    df = pd.concat(frames, ignore_index=True)
    sc = df[df["kind"] == "scene"]
    piv = sc.pivot_table(
        index="subject", columns="family", values=["N_pct", "SDR", "Garb_pct", "env_r"]
    )
    piv.round(2).to_csv(OUT_DIR / "p17_mixed_summary.csv")
    print(piv.round(2).to_string())
    # weak component / events / bg voice / clean separately
    for col, name in (
        ("frac_src2", "weak component (src2) energy fraction %"),
        ("ev_contrast_out_db", "transient event contrast dB (out)"),
        ("r_bgspeech", "background speech correlation"),
    ):
        if col in df.columns:
            t = sc.pivot_table(index="subject", columns="family", values=col)
            print(f"\n=== {name} ===")
            print(t.round(2).to_string())
            t.round(3).to_csv(OUT_DIR / f"p17_mixed_{col}.csv")
    cl = df[df["kind"] == "clean"].groupby("subject")["clean_rms_db"].median()
    print("\n=== clean false output median dB ===")
    print(cl.round(2).to_string())
    print(f"\nsaved {OUT_DIR / 'p17_mixed_summary.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[r for r in P17_RUNS])
    p.add_argument("--out", default="p17_decision_table.csv")
    p.add_argument("--mixed-summary", action="store_true")
    p.add_argument(
        "--bootstrap",
        nargs=2,
        metavar=("A", "B"),
        help="runA:epA runB:epB paired per-file bootstrap on standard val",
    )
    a = p.parse_args()
    if a.mixed_summary:
        cmd_mixed_summary()
        return
    if a.bootstrap:
        ra, ea = a.bootstrap[0].split(":")
        rb, eb = a.bootstrap[1].split(":")
        merged = paired_deltas(ra, int(ea), rb, int(eb))
        print(f"=== bootstrap 95% CI, {rb}@{eb} vs {ra}@{ea} (2000, seed 1500) ===")
        for kind in KINDS:
            for metric in ("N%", "SDR"):
                ci = bootstrap_ci(merged, kind, metric)
                if ci:
                    print(
                        f"{kind} {metric}: mean {ci['mean']:+.3f} "
                        f"[{ci['ci_lo']:+.3f}, {ci['ci_hi']:+.3f}] "
                        f"({ci['n_files']} files, {ci['n_categories']} categories)"
                    )
        return
    cmd_table(a.runs, a.out)


if __name__ == "__main__":
    main()
