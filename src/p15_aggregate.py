"""Phase 15 aggregation: decision tables per PLAN.md block E.

For every (run, epoch) with a val CSV: group metrics (N/S/Garb/SDR/env_r/
rms_vs_n_db), absolute clean RMS and clean_gap, deltas vs epoch 0 (= frozen
exp11c), feasibility per rule E1 (non-rounded), transient/varying success per
rule E2, and the seed-42 ranking. Includes failed/truncated runs.

Also: --verify-b reproduces the phase-14 env trajectories (epochs 1-10) against
the local p14 CSVs, and --bootstrap computes 95% bootstrap CIs (2000 resamples,
seed 1500) of paired per-file deltas within categories for a chosen pair of
run/epoch points.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT

KINDS = ("ambient", "transient", "varying")
RUNS_DIR = ROOT / "runs" / "specsub_soft"


def load_epoch(run: str, epoch: int) -> pd.DataFrame | None:
    path = RUNS_DIR / run / f"val_{epoch}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def group_means(df: pd.DataFrame) -> dict:
    out = {}
    for kind in KINDS:
        g = df[df["kind"] == kind]
        if not len(g):
            continue
        out[kind] = {
            "N": float(g["N%"].mean()),
            "S": float(g["S%"].mean()),
            "Garb": float(g["Garb%"].mean()),
            "SDR": float(g["SDR"].mean()),
            "env_r": float(g["env_r"].mean()),
            "rms_vs_n": float(g["rms_vs_n_db"].mean()),
        }
    cl = df[df["bucket"] == "clean"]["rms_db"]
    out["clean_rms"] = float(cl.mean()) if len(cl) else float("nan")
    out["clean_gap"] = (
        float(df["clean_gap_db"].dropna().iloc[0])
        if df["clean_gap_db"].notna().any()
        else float("nan")
    )
    return out


def feasible(m0: dict, m1: dict) -> tuple[bool, str]:
    """Rule E1 on non-rounded values; returns (ok, reason)."""
    for kind in KINDS:
        if kind not in m1 or kind not in m0:
            return False, f"missing {kind}"
        dN = m1[kind]["N"] - m0[kind]["N"]
        dSDR = m1[kind]["SDR"] - m0[kind]["SDR"]
        if dN < -1.0:
            return False, f"dN {kind} {dN:+.3f}"
        if dSDR < -0.1:
            return False, f"dSDR {kind} {dSDR:+.3f}"
        if m1[kind]["S"] > 5.0:
            return False, f"S {kind} {m1[kind]['S']:.3f}"
    gap0, gap1 = m0["clean_gap"], m1["clean_gap"]
    if gap1 < 20.0:
        return False, f"clean_gap {gap1:.3f}"
    if gap0 - gap1 > 2.0:
        return False, f"gap drop {gap0 - gap1:.3f}"
    return True, ""


def success(m0: dict, m1: dict, kind: str) -> bool:
    return (
        m1[kind]["N"] - m0[kind]["N"] >= 2.0
        and m1[kind]["SDR"] - m0[kind]["SDR"] >= 0.2
    )


def collect(run: str, epochs: list[int]) -> list[dict]:
    df0 = load_epoch(run, 0)
    if df0 is None:
        return []
    m0 = group_means(df0)
    rows = []
    for ep in epochs:
        df = load_epoch(run, ep)
        if df is None:
            continue
        m1 = group_means(df)
        ok, reason = feasible(m0, m1)
        row = dict(run=run, epoch=ep, feasible=ok, reason=reason)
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
        rows.append(row)
    return rows


def rank_seed42(rows: list[dict], kind: str = "transient") -> list[dict]:
    """Rule E2 preference among feasible seed-42 points (kind = transient for
    C/D, varying for the B long control per PLAN B)."""
    feas = [r for r in rows if r["feasible"]]
    order = sorted(
        feas,
        key=lambda r: (
            not r[f"{kind}_success"],
            -r[f"{kind}_dSDR"],
            -r[f"{kind}_dN"],
            r["epoch"],
        ),
    )
    return order


def verify_b(run: str, ref_run: str, epochs=range(1, 11)) -> None:
    print(f"=== verify {run} vs {ref_run} (epochs 1-10) ===")
    worst = 0.0
    for ep in epochs:
        a, b = load_epoch(run, ep), load_epoch(ref_run, ep)
        if a is None or b is None:
            print(f"epoch {ep}: missing")
            continue
        merged = a.merge(
            b, on=["kind", "source_file", "fg_index", "snr_db"], suffixes=("_a", "_b")
        )
        assert len(merged) == len(a) == len(b), (len(merged), len(a), len(b))
        for col in ("N%", "S%", "SDR", "rms_vs_n_db"):
            d = float((merged[f"{col}_a"] - merged[f"{col}_b"]).abs().max())
            worst = max(worst, d)
        gap_a = a["clean_gap_db"].dropna().iloc[0]
        gap_b = b["clean_gap_db"].dropna().iloc[0]
        worst = max(worst, abs(gap_a - gap_b))
    print(f"max abs diff over epochs 1-10 (N/S/SDR/rms_vs_n/clean_gap): {worst:.6f}")


def paired_deltas(run_a: str, ep_a: int, run_b: str, ep_b: int):
    """Paired per-file deltas (b - a) on identical val examples."""
    a, b = load_epoch(run_a, ep_a), load_epoch(run_b, ep_b)
    assert a is not None and b is not None
    keys = ["kind", "category", "source_file", "fg_index", "snr_db"]
    merged = a.merge(b, on=keys, suffixes=("_a", "_b"))
    assert len(merged) == len(a)
    return merged


def bootstrap_ci(
    merged: pd.DataFrame, kind: str, metric: str, n_boot=2000, seed=1500
) -> dict:
    """95% CI of the mean paired delta, resampling files within categories
    (2000 resamples, seed 1500). Frames are never treated as independent."""
    rng = np.random.default_rng(seed)
    g = merged[merged["kind"] == kind]
    if not len(g):
        return {}
    delta = (g[f"{metric}_b"] - g[f"{metric}_a"]).to_numpy()
    cats = g["category"].to_numpy()
    by_cat = {c: delta[cats == c] for c in np.unique(cats)}
    boots = []
    for _ in range(n_boot):
        sample = np.concatenate(
            [v[rng.integers(0, len(v), len(v))] for v in by_cat.values()]
        )
        boots.append(float(sample.mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(
        kind=kind,
        metric=metric,
        mean=float(delta.mean()),
        ci_lo=float(lo),
        ci_hi=float(hi),
        n_files=int(len(delta)),
        n_categories=len(by_cat),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[])
    p.add_argument(
        "--epochs", type=int, nargs="+", default=[1, 2, 5, 10, 15, 20, 25, 30]
    )
    p.add_argument("--verify-b", action="store_true")
    p.add_argument(
        "--bootstrap",
        nargs=2,
        metavar=("A", "B"),
        help="runA:epA runB:epB, e.g. p15_c0:0 p15_c0:15",
    )
    p.add_argument("--out", default="p15_decision_table.csv")
    p.add_argument("--rank-kind", choices=["transient", "varying"], default="transient")
    a = p.parse_args()

    if a.verify_b:
        for seed, ref in ((42, "p14_env"), (43, "p14_env43"), (44, "p14_env44")):
            verify_b(f"p15_env{seed}", ref)
        return

    rows = []
    for run in a.runs:
        rows.extend(collect(run, a.epochs))
    if not rows:
        print("no data")
        return
    df = pd.DataFrame(rows)
    cols = [
        "run",
        "epoch",
        "feasible",
        "reason",
        "transient_success",
        "varying_success",
        "transient_dN",
        "transient_dSDR",
        "transient_S",
        "varying_dN",
        "varying_dSDR",
        "varying_S",
        "ambient_dN",
        "ambient_dSDR",
        "ambient_S",
        "transient_N",
        "transient_SDR",
        "varying_N",
        "varying_SDR",
        "ambient_N",
        "ambient_SDR",
        "clean_gap",
        "clean_rms",
    ]
    cols = [c for c in cols if c in df.columns]
    out = ROOT / "results" / "metrics" / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].round(4).to_csv(out, index=False)
    print(df[cols].round(3).to_string(index=False))
    print(f"\nsaved {out}")

    r42 = [
        r
        for r in rows
        if r["run"]
        in (
            "p15_env42",
            "p15_c0",
            "p15_c1",
            "p15_c2",
            "p15_c3",
            "p15_d1",
            "p15_d2",
            "p15_d3",
        )
    ]
    ranked = rank_seed42(r42, a.rank_kind)
    if ranked:
        print(f"\n=== seed-42 feasible ranking (rule E2, kind={a.rank_kind}) ===")
        for r in ranked[:10]:
            print(
                f"{r['run']} ep {r['epoch']}: tN {r['transient_dN']:+.2f} "
                f"tSDR {r['transient_dSDR']:+.2f} vN {r['varying_dN']:+.2f} "
                f"vSDR {r['varying_dSDR']:+.2f} gap {r['clean_gap']:.2f} "
                f"t_success={r['transient_success']} v_success={r['varying_success']}"
            )

    if a.bootstrap:
        ra, ea = a.bootstrap[0].split(":")
        rb, eb = a.bootstrap[1].split(":")
        merged = paired_deltas(ra, int(ea), rb, int(eb))
        print(
            f"\n=== bootstrap 95% CI, {rb}@{eb} vs {ra}@{ea} (2000 resamples, seed 1500) ==="
        )
        for kind in KINDS:
            for metric in ("N%", "SDR"):
                ci = bootstrap_ci(merged, kind, metric)
                if ci:
                    print(
                        f"{kind} {metric}: mean {ci['mean']:+.3f} "
                        f"[{ci['ci_lo']:+.3f}, {ci['ci_hi']:+.3f}] "
                        f"({ci['n_files']} files, {ci['n_categories']} categories)"
                    )


if __name__ == "__main__":
    main()
