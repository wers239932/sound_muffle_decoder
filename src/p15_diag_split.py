"""Phase 15 block A: split denoiser losses from decoder losses.

PLAN.md section A. Uses the already-scaled s and n from build(). Checks the
stored y against a re-applied D(s+n). Diagnostic only (never available to the
working decoder): d = D(s+n) - D(s) with the same settings and an independent
state reset, and for exp11c f(y) - f(D(s)). On clean both differences must be
near zero. On transient clips, per clip: correlation with n, SDR, RMS ratio to
n on active frames, projection onto n and residual (frame-wise quantities,
20 ms window / 10 ms hop / -30 dB threshold vs the max reference frame RMS).
The first 50 ms from the event start and the pauses are compared separately.
Medians are shown per clip, per category (8) and per SNR.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .metrics_extra import decomp_np
from .noise_only import build

FRAME = 320  # 20 ms @ 16 kHz
HOP = 160  # 10 ms
ACT_DB = -30.0
HEAD_MS = 50  # first 50 ms from the event start


def frame_rms(x: np.ndarray) -> np.ndarray:
    n = 1 + (len(x) - FRAME) // HOP
    fr = np.lib.stride_tricks.as_strided(
        x, shape=(n, FRAME), strides=(x.strides[0] * HOP, x.strides[0])
    )
    return np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1) + 1e-12)


def active_mask(n_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = frame_rms(n_ref)
    thr = r.max() * 10.0 ** (ACT_DB / 20.0)
    return r > thr, r


def proj_on_n(sig: np.ndarray, n_ref: np.ndarray) -> tuple[float, float, float]:
    """Projection coefficient onto n (mean-removed) plus residual RMS ratio."""
    v = n_ref - np.mean(n_ref)
    y = sig - np.mean(sig)
    vn = float(np.dot(v, v))
    if vn < 1e-12:
        return float("nan"), float("nan"), float("nan")
    c = float(np.dot(y, v) / vn)
    resid = y - c * v
    return (
        c,
        float(c * np.sqrt(vn)),
        float(np.sqrt(np.mean(resid**2)) / (np.sqrt(vn / len(v)) + 1e-12)),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--out", default="p15_diag_split.csv")
    a = p.parse_args()
    d = a.denoiser
    va = build("val", d)
    model, arch, _ = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")

    # 1) y vs re-applied D(s+n): the stored input must be reproducible.
    max_dy = 0.0
    for i in range(len(va["input"])):
        x = va["speech"][i] + va["noise"][i]
        y2 = apply_denoiser(d, x)
        max_dy = max(max_dy, float(np.max(np.abs(y2 - va["input"][i]))))
    print(f"max |D(s+n) - stored y| over {len(va['input'])} clips: {max_dy:.3e}")

    # 2) f(y) (exp11c output) and f(D(s)) with an independent forward pass.
    ds_list, fy_list = [], []
    for i in range(len(va["input"])):
        ds = apply_denoiser(d, va["speech"][i].astype(np.float64))
        ds_list.append(ds.astype(np.float32))
    ds_arr = np.stack(ds_list)
    inp_for_f = np.concatenate([va["input"], ds_arr])  # independent reset: one call
    f_out = predict_array(model, arch, inp_for_f, batch_size=8)
    f_y = f_out[: len(va["input"])]
    f_ds = f_out[len(va["input"]) :]
    assert np.isfinite(f_out).all()

    rows = []
    clean_d_max = 0.0
    clean_df_max = 0.0
    for i, m in enumerate(va["meta"]):
        y = va["input"][i]
        n = va["noise"][i]
        d_sig = y - ds_arr[i]  # D(s+n) - D(s)
        df_sig = f_y[i] - f_ds[i]  # f(y) - f(D(s))
        if m.get("group") == "clean":
            clean_d_max = max(clean_d_max, float(np.max(np.abs(d_sig))))
            clean_df_max = max(clean_df_max, float(np.max(np.abs(df_sig))))
            continue
        act, r = active_mask(n)
        row = dict(
            group=m["group"],
            category=m["category"],
            snr_db=m["snr_db"],
            source_file=m["source_file"],
            n_act=int(act.sum()) if act is not None else 0,
        )
        if not act.any():
            row["skipped_empty_mask"] = True
            rows.append(row)
            continue
        # event start: first active frame; first 50 ms from it
        start = int(np.argmax(act))
        head_frames = act.copy()
        head_frames[start + max(1, int(HEAD_MS / 10.0)) :] = False  # first 50 ms
        tail_frames = act.copy()
        tail_frames[: start + max(1, int(HEAD_MS / 10.0))] = False
        pause = ~act
        for tag, sig in (("d", d_sig), ("df", df_sig), ("y", y), ("fy", f_y[i])):
            o = frame_rms(sig.astype(np.float64))
            ratio = 20.0 * np.log10((o + 1e-12) / (r + 1e-12))
            c, _, resid_ratio = proj_on_n(sig.astype(np.float64), n.astype(np.float64))
            corr = (
                float(np.corrcoef(sig, n)[0, 1])
                if np.std(sig) > 1e-12 and np.std(n) > 1e-12
                else float("nan")
            )
            # SDR of sig vs n (scale-aware, from the shared decomposition)
            _, _, _, sdr = decomp_np(sig, va["speech"][i], n)
            row[f"{tag}_corr_n"] = corr
            row[f"{tag}_sdr_db"] = sdr
            row[f"{tag}_proj_c"] = c
            row[f"{tag}_resid_rms_ratio"] = resid_ratio
            row[f"{tag}_act_med_db"] = float(np.median(ratio[act]))
            row[f"{tag}_head_med_db"] = (
                float(np.median(ratio[head_frames]))
                if head_frames.any()
                else float("nan")
            )
            row[f"{tag}_tail_med_db"] = (
                float(np.median(ratio[tail_frames]))
                if tail_frames.any()
                else float("nan")
            )
            row[f"{tag}_pause_med_db"] = (
                float(np.median(ratio[pause])) if pause.any() else float("nan")
            )
        rows.append(row)

    print(
        f"clean clips: max |D(s+n)-D(s)| = {clean_d_max:.3e}, max |f(y)-f(D(s))| = {clean_df_max:.3e}"
    )

    df = pd.DataFrame(rows)
    tr = df[df["group"] == "transient"].copy()
    n_skip = int(
        tr.get("skipped_empty_mask", pd.Series(dtype=bool)).fillna(False).sum()
    )
    print(f"transient clips: {len(tr)}, skipped empty masks: {n_skip}")

    sig_tags = ["d", "df", "y", "fy"]
    print("\n=== transient: pooled medians (active frames) ===")
    for tag in sig_tags:
        print(
            f"{tag:3s} act {tr[f'{tag}_act_med_db'].median():+6.2f} dB | "
            f"head50ms {tr[f'{tag}_head_med_db'].median():+6.2f} | "
            f"tail {tr[f'{tag}_tail_med_db'].median():+6.2f} | "
            f"pause {tr[f'{tag}_pause_med_db'].median():+6.2f} | "
            f"corr_n {tr[f'{tag}_corr_n'].median():+.3f} | "
            f"SDR {tr[f'{tag}_sdr_db'].median():+.2f} | "
            f"proj_c {tr[f'{tag}_proj_c'].median():+.3f} | "
            f"resid_ratio {tr[f'{tag}_resid_rms_ratio'].median():+.3f}"
        )

    print("\n=== transient per category (median of per-clip medians) ===")
    for tag in sig_tags:
        print(f"\n-- signal {tag} --")
        print(
            tr.groupby("category")
            .agg(
                n=("act_med_db" if False else f"{tag}_act_med_db", "size"),
                act_db=(f"{tag}_act_med_db", "median"),
                head_db=(f"{tag}_head_med_db", "median"),
                corr=(f"{tag}_corr_n", "median"),
                sdr=(f"{tag}_sdr_db", "median"),
                proj=(f"{tag}_proj_c", "median"),
                resid=(f"{tag}_resid_rms_ratio", "median"),
            )
            .to_string()
        )

    print("\n=== transient per SNR ===")
    for tag in sig_tags:
        print(
            tr.groupby("snr_db")
            .agg(
                act_db=(f"{tag}_act_med_db", "median"), corr=(f"{tag}_corr_n", "median")
            )
            .to_string()
        )

    print("\n=== ambient / varying (active frames, medians) ===")
    for grp in ("ambient", "varying"):
        g = df[df["group"] == grp]
        if not len(g):
            continue
        for tag in sig_tags:
            print(
                f"{grp} {tag}: act {g[f'{tag}_act_med_db'].median():+6.2f} dB, "
                f"corr_n {g[f'{tag}_corr_n'].median():+.3f}, proj {g[f'{tag}_proj_c'].median():+.3f}"
            )

    out = ROOT / "results" / "metrics" / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
