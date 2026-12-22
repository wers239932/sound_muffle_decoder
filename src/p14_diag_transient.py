"""Phase 14 diagnostic: transient active-frame level error of exp11c on val.

PLAN.md section 2.1: compare output vs reference energy in active frames and
pauses (20 ms window, 10 ms hop, activity at -30 dB relative to the max frame
RMS of the reference in the clip, silence excluded). If the median level error
on active frames is below -1 dB, the RMS-envelope loss experiment is warranted.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .audio_utils import rms
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .noise_only import build

FRAME = 320  # 20 ms @ 16 kHz
HOP = 160  # 10 ms
ACT_DB = -30.0


def frame_rms(x: np.ndarray) -> np.ndarray:
    n = 1 + (len(x) - FRAME) // HOP
    fr = np.lib.stride_tricks.as_strided(
        x, shape=(n, FRAME), strides=(x.strides[0] * HOP, x.strides[0])
    )
    return np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-12)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--out", default="p14_transient_level_diag.csv")
    a = p.parse_args()
    d = a.denoiser
    va = build("val", d)
    model, arch, _ = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")
    pred = predict_array(model, arch, va["input"], batch_size=8)

    rows, all_act_err, all_pause_err = [], [], []
    for i, m in enumerate(va["meta"]):
        if m.get("group") != "transient":
            continue
        r = frame_rms(va["noise"][i])
        o = frame_rms(pred[i])
        thr = r.max() * 10.0 ** (ACT_DB / 20.0)
        act = r > thr
        if not act.any():
            continue
        err_db = 20.0 * np.log10((o[act] + 1e-12) / (r[act] + 1e-12))
        all_act_err.append(err_db)
        row = dict(
            category=m["category"],
            snr_db=m["snr_db"],
            source_file=m["source_file"],
            n_act=int(act.sum()),
            med_err_db=float(np.median(err_db)),
            frac_below_m1db=float(np.mean(err_db < -1.0)),
            act_rms_ref_db=float(20 * np.log10(rms(va["noise"][i]) + 1e-12)),
            act_rms_out_db=float(20 * np.log10(rms(pred[i]) + 1e-12)),
        )
        if (~act).any():
            pr = np.sqrt(np.mean(r[~act] ** 2))
            po = np.sqrt(np.mean(o[~act] ** 2))
            row["pause_err_db"] = float(20 * np.log10((po + 1e-12) / (pr + 1e-12)))
            all_pause_err.append(row["pause_err_db"])
        else:
            row["pause_err_db"] = float("nan")
        rows.append(row)

    df = pd.DataFrame(rows)
    pooled = np.concatenate(all_act_err) if all_act_err else np.array([np.nan])
    print(f"transient clips: {len(df)}, pooled active frames: {len(pooled)}")
    print(f"pooled median active-frame level error: {np.median(pooled):+.2f} dB")
    print(f"median of per-clip medians: {df['med_err_db'].median():+.2f} dB")
    print(f"pooled fraction of active frames below -1 dB: {np.mean(pooled < -1.0):.3f}")
    if all_pause_err:
        print(f"median pause level error: {np.median(all_pause_err):+.2f} dB")
    print("\nper category (median of per-clip medians, n clips):")
    print(
        df.groupby("category")
        .agg(
            n=("med_err_db", "size"),
            med_err=("med_err_db", "median"),
            frac_below=("frac_below_m1db", "median"),
            pause=("pause_err_db", "median"),
        )
        .to_string()
    )
    print("\nper SNR:")
    print(
        df.groupby("snr_db")
        .agg(n=("med_err_db", "size"), med_err=("med_err_db", "median"))
        .to_string()
    )
    out = ROOT / "results" / "metrics" / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
