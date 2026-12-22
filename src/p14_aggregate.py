"""Phase 14 helper: aggregate a run folder into per-group tables with deltas.

Usage: python -m src.p14_aggregate --run p14_f [--base-run p14_c]
Prints per-epoch group metrics (N/S/Garb/SDR/env_r/rms_vs_n_db), clean RMS and
clean_gap, deltas vs epoch 0 of the same run, and (optionally) per-SNR and
per-category breakdowns for chosen epochs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .exp11b_real_pit_and_asr import ROOT

KINDS = ("ambient", "transient", "varying")


def load(run: str, denoiser: str = "specsub_soft") -> dict[int, pd.DataFrame]:
    folder = ROOT / "runs" / denoiser / run
    out = {}
    for p in sorted(folder.glob("val_*.csv")):
        tag = p.stem.split("_")[1]
        if tag.isdigit():
            out[int(tag)] = pd.read_csv(p)
    return out


def group_row(df: pd.DataFrame, kind: str) -> dict:
    g = df[df["kind"] == kind]
    return dict(
        N=g["N%"].mean(),
        S=g["S%"].mean(),
        Garb=g["Garb%"].mean(),
        SDR=g["SDR"].mean(),
        env_r=g["env_r"].mean(),
        rms_vs_n=g["rms_vs_n_db"].mean(),
    )


def clean_info(df: pd.DataFrame) -> tuple[float, float]:
    cl = df[df["kind"] == "clean"]
    rms_db = float(cl["rms_db"].mean()) if "rms_db" in cl else float("nan")
    return rms_db, float(df["clean_gap_db"].iloc[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--epochs", default="")
    p.add_argument("--by-snr", type=int, default=None)
    p.add_argument("--by-cat", type=int, default=None)
    a = p.parse_args()
    tables = load(a.run, a.denoiser)
    base = tables[0]
    print(f"=== {a.run} (epochs: {sorted(tables)}) ===")
    hdr = "ep  " + "  ".join(f"{k}: N/S/G/SDR/env/rms" for k in KINDS) + "  clean_gap"
    print(hdr)
    b = {k: group_row(base, k) for k in KINDS}
    for ep in sorted(tables):
        df = tables[ep]
        parts = []
        for k in KINDS:
            r = group_row(df, k)
            parts.append(
                f"{r['N']:5.2f}/{r['S']:4.2f}/{r['Garb']:5.2f}/{r['SDR']:+5.2f}/{r['env_r']:.2f}/{r['rms_vs_n']:+6.2f}"
            )
        _, gap = clean_info(df)
        print(f"{ep:2d}  " + "  ".join(parts) + f"  {gap:6.2f}")
    print("\ndeltas vs epoch 0 (dN p.p. / dSDR dB / dS p.p.):")
    for ep in sorted(tables):
        if ep == 0:
            continue
        df = tables[ep]
        parts = []
        for k in KINDS:
            r = group_row(df, k)
            parts.append(
                f"{k}: {r['N'] - b[k]['N']:+5.2f}/{r['SDR'] - b[k]['SDR']:+5.2f}/{r['S'] - b[k]['S']:+5.2f}"
            )
        _, gap = clean_info(df)
        print(
            f"ep {ep:2d}  "
            + "  ".join(parts)
            + f"  gap_drop {gap - clean_info(base)[1]:+.2f}"
        )

    if a.by_snr is not None:
        df = tables[a.by_snr]
        print(f"\n=== {a.run} epoch {a.by_snr} by SNR (N/SDR) ===")
        for k in KINDS:
            g = (
                df[df["kind"] == k]
                .groupby("snr_db")
                .agg(N=("N%", "mean"), SDR=("SDR", "mean"))
            )
            print(k, g.to_dict("index"))
    if a.by_cat is not None:
        df = tables[a.by_cat]
        print(
            f"\n=== {a.run} epoch {a.by_cat} by category (n, N, SDR, dN, dSDR vs ep0) ==="
        )
        b0 = base.set_index(["kind", "category"])
        rows = []
        for (kind, cat), g in df.groupby(["kind", "category"]):
            g0 = base[(base["kind"] == kind) & (base["category"] == cat)]
            rows.append(
                dict(
                    kind=kind,
                    category=cat,
                    n=len(g),
                    N=g["N%"].mean(),
                    SDR=g["SDR"].mean(),
                    dN=g["N%"].mean() - g0["N%"].mean(),
                    dSDR=g["SDR"].mean() - g0["SDR"].mean(),
                )
            )
        out = pd.DataFrame(rows).sort_values("dSDR")
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
