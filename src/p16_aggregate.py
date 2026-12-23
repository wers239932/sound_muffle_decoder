"""Phase 16 aggregation: decision tables per PLAN.md block E.

Reuses the phase-15 rules from src/p15_aggregate.py (feasibility E1,
transient/varying success E2, seed-42 ranking, paired per-file bootstrap CIs).
Adds --verify-env60: the fresh 60-epoch run p16_env42_60 must reproduce
p15_env42 bit-exactly on epochs 1..30 (phase 15 proved deterministic
reproduction; any diff > 0 means the stream diverged and must be explained).
"""

from __future__ import annotations

import argparse

import pandas as pd

from .exp11b_real_pit_and_asr import ROOT
from .p15_aggregate import (
    KINDS,
    bootstrap_ci,
    collect,
    load_epoch,
    paired_deltas,
    rank_seed42,
    verify_b,
)

P16_RUNS = ("p16_env42_60", "p16_c3w512", "p16_c4w512")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=list(P16_RUNS))
    p.add_argument(
        "--epochs",
        type=int,
        nargs="+",
        default=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
    )
    p.add_argument(
        "--verify-env60",
        action="store_true",
        help="bit-exact check p16_env42_60 vs p15_env42 on epochs 1..30",
    )
    p.add_argument(
        "--bootstrap",
        nargs=2,
        metavar=("A", "B"),
        help="runA:epA runB:epB, e.g. p15_env42:20 p16_c3w512:15",
    )
    p.add_argument("--out", default="p16_decision_table.csv")
    p.add_argument("--rank-kind", choices=["transient", "varying"], default="transient")
    a = p.parse_args()

    if a.verify_env60:
        verify_b("p16_env42_60", "p15_env42", epochs=range(1, 31))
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

    r42 = [r for r in rows if r["run"] in P16_RUNS]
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
