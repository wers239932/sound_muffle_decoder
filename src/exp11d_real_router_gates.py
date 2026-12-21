"""Phase 11D: Real-world Router (incl. DF3 lim20 + RNNoise), Clean Gates, and Real Noise Classifiers.

Evaluates on held-out `bench_v4_real/test` (unseen DEMAND scenes, unseen SLR28 RIRs,
unseen test-clean speakers, 50% foreground mic reverb!) across float32, MP3 64k, Opus 16k/32k.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .exp10_robustness_and_gate import (
    _apply_fixed_codec,
    _codec_augment_batch,
    _eval_mag_cls,
    _train_mag_cls,
)
from .exp9b_pit_separator import load_pit_ckpt, predict_stems
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df
from .prepare_bench_v4_real import load_v4
from .exp11b_real_pit_and_asr import BG_SET, _subset

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"

DENOISERS_V4 = ["deepfilternet", "df3_lim20", "dns64", "rnnoise", "noisereduce_stat", "specsub_soft"]


def run_real_router() -> pd.DataFrame:
    print("\n=== [Exp11D-1] Real-World Codec-Robust Denoiser-ID Router (6 denoisers incl. DF3 lim20) ===", flush=True)
    rng = np.random.default_rng(1150)
    tr_xs, tr_ys, va_xs, va_ys = [], [], [], []
    for di, d in enumerate(DENOISERS_V4):
        tr = load_v4("train", d)
        va = load_v4("val", d)
        idx = rng.choice(len(tr["input"]), size=400, replace=False)
        tr_xs.append(_codec_augment_batch(tr["input"][idx], rng))
        tr_ys.append(np.full(len(idx), di, dtype=np.int64))
        va_xs.append(_codec_augment_batch(va["input"][:80], rng))
        va_ys.append(np.full(80, di, dtype=np.int64))
    tr_x, tr_y = np.concatenate(tr_xs), np.concatenate(tr_ys)
    va_x, va_y = np.concatenate(va_xs), np.concatenate(va_ys)

    ck_p = CKPT_DIR / "exp11d_router_real6.pt"
    rob_m, val_f1 = _train_mag_cls(tr_x, tr_y, va_x, va_y, num_classes=len(DENOISERS_V4), epochs=14, base_ch=20, save_path=ck_p)
    print(f"  saved {ck_p.name} (val_macro_f1={val_f1:.3f})", flush=True)

    rows = []
    for codec in ["float32", "mp3_64k", "opus_32k", "opus_16k"]:
        xs, ys = [], []
        for di, d in enumerate(DENOISERS_V4):
            te = load_v4("test", d)
            xs.append(_apply_fixed_codec(te["input"][:120], codec))
            ys.append(np.full(120, di, dtype=np.int64))
        tx, ty = np.concatenate(xs), np.concatenate(ys)
        _, acc, mf1 = _eval_mag_cls(rob_m, tx, ty)
        row = {"codec": codec, "acc": round(acc, 3), "macro_f1": round(mf1, 3)}
        rows.append(row)
        print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp11d_router_real6.csv", index=False)
    json.dump({"denoisers": DENOISERS_V4, "results": rows}, open(METRICS_DIR / "exp11d_router_real6.json", "w"), indent=2)
    return df


def run_real_gates() -> pd.DataFrame:
    print("\n=== [Exp11D-2] Real-World Clean Gates (over exp11b_real_pit) ===", flush=True)
    from sklearn.metrics import roc_auc_score
    rows = []
    for d in DENOISERS_V4:
        tr = load_v4("train", d)
        va = load_v4("val", d)
        te = load_v4("test", d)
        tr_y = np.array([0 if m["class"] == "clean" else 1 for m in tr["meta"]], dtype=np.int64)
        va_y = np.array([0 if m["class"] == "clean" else 1 for m in va["meta"]], dtype=np.int64)
        te_y = np.array([0 if m["class"] == "clean" else 1 for m in te["meta"]], dtype=np.int64)
        cl_idx = np.where(tr_y == 0)[0]
        rep = np.repeat(cl_idx, 3)
        tr_x_bal = np.concatenate([tr["input"], tr["input"][rep]], axis=0)
        tr_y_bal = np.concatenate([tr_y, tr_y[rep]], axis=0)
        ck_p = CKPT_DIR / f"exp11d_clean_gate_real_{d}.pt"
        gm, vauc = _train_mag_cls(tr_x_bal, tr_y_bal, va["input"], va_y, num_classes=2, epochs=12, base_ch=16, save_path=ck_p)
        va_p, _, _ = _eval_mag_cls(gm, va["input"], va_y)
        te_p, _, _ = _eval_mag_cls(gm, te["input"], te_y)
        tauc = float(roc_auc_score(te_y, te_p[:, 1]))
        thr = float(np.clip(np.percentile(va_p[va_y == 1, 1], 5), 0.15, 0.85))
        pred_n = (te_p[:, 1] >= thr).astype(np.float32)

        raw_gap, gated_gap, n_delta = float("nan"), float("nan"), float("nan")
        pit_ck = CKPT_DIR / f"exp11b_real_pit_{d}.pt"
        if pit_ck.exists():
            sub = _subset(te, BG_SET)
            sub_y = np.array([0 if m["class"] == "clean" else 1 for m in sub["meta"]], dtype=np.int64)
            sp_p, _, _ = _eval_mag_cls(gm, sub["input"], sub_y)
            pm = load_pit_ckpt(pit_ck)
            _, raw_p = predict_stems(pm, sub["input"], batch_size=24)
            g = np.clip((sp_p[:, 1] - (thr - 0.15)) / 0.30, 0.0, 1.0)[:, None].astype(np.float32)
            dr = evaluate_predictions_df(raw_p, sub["speech"], sub["noise"], sub["meta"], d, "raw")
            dg = evaluate_predictions_df(raw_p * g, sub["speech"], sub["noise"], sub["meta"], d, "gated")
            raw_gap = clean_gap_from_df(dr)
            gated_gap = clean_gap_from_df(dg)
            n_delta = float(dg[dg["bucket"] != "clean"]["N%"].mean() - dr[dr["bucket"] != "clean"]["N%"].mean())

        row = {
            "denoiser": d,
            "val_auroc": round(vauc, 3),
            "test_auroc": round(tauc, 3),
            "noisy_tpr": round(float(pred_n[te_y == 1].mean()), 3),
            "clean_fpr": round(float(pred_n[te_y == 0].mean()), 3),
            "raw_clean_gap_db": round(raw_gap, 2),
            "gated_clean_gap_db": round(gated_gap, 2),
            "N%_delta": round(n_delta, 2) if np.isfinite(n_delta) else np.nan,
        }
        rows.append(row)
        print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp11d_clean_gates_real.csv", index=False)
    return df


def run_real_classifiers() -> pd.DataFrame:
    print("\n=== [Exp11D-3] Real-World 7-Class Noise/BG-Voice Type Classifiers ===", flush=True)
    rng = np.random.default_rng(1160)
    rows = []
    for d in DENOISERS_V4:
        tr = load_v4("train", d)
        va = load_v4("val", d)
        te = load_v4("test", d)
        tr_y = np.array([m["class_idx"] for m in tr["meta"]], dtype=np.int64)
        va_y = np.array([m["class_idx"] for m in va["meta"]], dtype=np.int64)
        te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)
        tr_x = np.concatenate([tr["input"], _codec_augment_batch(tr["input"], rng, probs=(0.0, 0.25, 0.25, 0.25, 0.25))], axis=0)
        tr_y_aug = np.concatenate([tr_y, tr_y], axis=0)
        va_x = _codec_augment_batch(va["input"], rng)
        ck_p = CKPT_DIR / f"exp11d_cls_real_{d}.pt"
        cm, _ = _train_mag_cls(tr_x, tr_y_aug, va_x, va_y, num_classes=7, epochs=14, base_ch=16, save_path=ck_p)
        for codec in ["float32", "mp3_64k", "opus_16k"]:
            tx = _apply_fixed_codec(te["input"], codec)
            _, acc, mf1 = _eval_mag_cls(cm, tx, te_y)
            row = {"denoiser": d, "codec": codec, "acc": round(acc, 3), "macro_f1": round(mf1, 3)}
            rows.append(row)
            print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp11d_cls_real.csv", index=False)
    return df


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    run_real_router()
    run_real_gates()
    run_real_classifiers()


if __name__ == "__main__":
    main()
