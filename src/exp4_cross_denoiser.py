"""Phase 4: Cross-denoiser generalization, N x N transfer matrix, LODO, and Denoiser-ID.

Directly answers the user's core question:
  "Can a model trained on one denoiser decode all denoisers, or only the one it trained on?"
Tests:
  1. Specialist UNet + Classifier trained per denoiser -> full N x N transfer matrix
  2. Multi-denoiser Generalist trained on union of all denoisers (matched steps)
  3. Leave-One-Denoiser-Out (LODO): train on N-1 denoisers, test on held-out unseen denoiser
  4. Denoiser-ID fingerprinting classifier (Router + Specialist feasibility)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

from .train_eval import (
    CACHE_DIR,
    compute_mean_train_mag_baseline,
    evaluate_classifier,
    evaluate_recover_unet,
    load_split_arrays,
    train_classifier,
    train_recover_unet,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "metrics"
CKPT_DIR = ROOT / "results" / "checkpoints"


def available_cached_denoisers() -> list[str]:
    tr_dir = CACHE_DIR / "train"
    keys = []
    for p in sorted(tr_dir.glob("denoised_*.npy")):
        d = p.stem.replace("denoised_", "")
        if (CACHE_DIR / "val" / f"denoised_{d}.npy").exists() and (CACHE_DIR / "test" / f"denoised_{d}.npy").exists():
            keys.append(d)
    return keys


def build_mixed_denoiser_split(split: str, denoisers: list[str], seed: int = 42, per_denoiser_limit: int | None = None):
    """Build balanced multi-denoiser dataset (using exact paired indices spread across denoisers)."""
    rng = np.random.default_rng(seed)
    base = load_split_arrays(split, denoisers[0])
    n = len(base["noise"])
    if per_denoiser_limit is None:
        # Take EVERY clip once, assigning each clip round-robin to one denoiser (zero duplicate target overfitting!)
        # OR duplicate clips across denoisers for larger capacity. Using all clips * k=len(denoisers) gives full exposure!
        inps, noises, speeches, metas, d_labels = [], [], [], [], []
        for di, d in enumerate(denoisers):
            arr = load_split_arrays(split, d)
            inps.append(arr["input"])
            noises.append(arr["noise"])
            speeches.append(arr["speech"])
            metas.extend(arr["meta"])
            d_labels.append(np.full(n, di, dtype=np.int64))
        inp = np.concatenate(inps, axis=0)
        noise = np.concatenate(noises, axis=0)
        speech = np.concatenate(speeches, axis=0)
        d_lab = np.concatenate(d_labels, axis=0)
        labels = np.array([m["class_idx"] for m in metas], dtype=np.int64)
        perm = rng.permutation(len(inp))
        return inp[perm], noise[perm], speech[perm], labels[perm], d_lab[perm], [metas[i] for i in perm]
    else:
        # Balanced random subset of size `per_denoiser_limit` per denoiser
        inps, noises, speeches, metas, d_labels = [], [], [], [], []
        for di, d in enumerate(denoisers):
            arr = load_split_arrays(split, d)
            idx = rng.choice(n, size=min(per_denoiser_limit, n), replace=False)
            inps.append(arr["input"][idx])
            noises.append(arr["noise"][idx])
            speeches.append(arr["speech"][idx])
            metas.extend([arr["meta"][i] for i in idx])
            d_labels.append(np.full(len(idx), di, dtype=np.int64))
        inp = np.concatenate(inps, axis=0)
        noise = np.concatenate(noises, axis=0)
        speech = np.concatenate(speeches, axis=0)
        d_lab = np.concatenate(d_labels, axis=0)
        labels = np.array([m["class_idx"] for m in metas], dtype=np.int64)
        perm = rng.permutation(len(inp))
        return inp[perm], noise[perm], speech[perm], labels[perm], d_lab[perm], [metas[i] for i in perm]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="*", default=None)
    parser.add_argument("--unet-epochs", type=int, default=10)
    parser.add_argument("--cls-epochs", type=int, default=16)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cls-mode", default="mag_only")
    parser.add_argument("--lodo-targets", nargs="*", default=None)
    parser.add_argument("--gen-per-d", type=int, default=250)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    avail = available_cached_denoisers()
    order_pref = ["specsub_soft", "specsub_hard", "noisereduce_stat", "wiener_dd", "rnnoise", "deepfilternet", "dns64"]
    default_list = [d for d in order_pref if d in avail] + [d for d in avail if d not in order_pref]
    denoisers = args.denoisers if args.denoisers else default_list
    denoisers = [d for d in denoisers if d in avail]
    print(f"[Exp4] Running cross-denoiser study on ({len(denoisers)}): {denoisers} (cls_mode={args.cls_mode})", flush=True)

    # Load all test splits once (shared noise/speech!)
    test_data = {d: load_split_arrays("test", d) for d in denoisers}
    tr0 = load_split_arrays("train", denoisers[0])
    mean_mag_base = compute_mean_train_mag_baseline(tr0["noise"], tr0["meta"])

    t0 = time.time()

    # 1. Train specialists (uniform architecture & epochs for fair N x N matrix!)
    specialists_u = {}
    specialists_c = {}
    for d in denoisers:
        print(f"\n--- Specialist: {d} ---", flush=True)
        tr = load_split_arrays("train", d)
        va = load_split_arrays("val", d)
        tr_y = np.array([m["class_idx"] for m in tr["meta"]], dtype=np.int64)
        va_y = np.array([m["class_idx"] for m in va["meta"]], dtype=np.int64)

        u_path = CKPT_DIR / f"exp4_spec_unet_{d}.pt"
        u_model, _ = train_recover_unet(
            tr["input"], tr["noise"], va["input"], va["noise"],
            input_mode="full", epochs=args.unet_epochs, batch_size=args.batch_size,
            base_ch=args.base_ch, save_path=u_path,
        )
        c_path = CKPT_DIR / f"exp4_spec_cls_{d}.pt"
        c_model, _ = train_classifier(
            tr["input"], tr_y, va["input"], va_y,
            num_classes=10, input_mode=args.cls_mode, epochs=args.cls_epochs,
            base_ch=16, save_path=c_path,
        )
        specialists_u[d] = u_model
        specialists_c[d] = c_model

    # 2. Full N x N Transfer Matrix!
    print("\n[Exp4A] Computing full N x N transfer matrix ...", flush=True)
    xfer_rows = []
    for tr_d in denoisers:
        u_m = specialists_u[tr_d]
        c_m = specialists_c[tr_d]
        for te_d in denoisers:
            te = test_data[te_d]
            te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)
            u_sum, _, preds = evaluate_recover_unet(
                u_m, te["input"], te["speech"], te["noise"], te["meta"],
                input_mode="full", mean_mag_baseline=mean_mag_base,
                return_preds=(tr_d == te_d),
            )
            c_res = evaluate_classifier(c_m, te["input"], te_y, input_mode=args.cls_mode)
            if tr_d == te_d and preds is not None:
                pred_dir = ROOT / "results" / "preds"
                pred_dir.mkdir(parents=True, exist_ok=True)
                np.save(pred_dir / f"exp4_diag_{tr_d}_logmag.npy", preds["logmag"].astype(np.float16))
                np.save(pred_dir / f"exp4_diag_{tr_d}_wav.npy", preds["wav"].astype(np.float32))
            xfer_rows.append({
                "train_denoiser": tr_d,
                "test_denoiser": te_d,
                "is_same": tr_d == te_d,
                "lsd_db": u_sum["lsd_db"],
                "psd_corr": u_sum["psd_corr"],
                "env_corr": u_sum["env_corr"],
                "logmag_corr_2d": u_sum["logmag_corr_2d"],
                "wav_sisdr": u_sum["wav_sisdr"],
                "wav_corr": u_sum["wav_corr"],
                "wav_corr_sp": u_sum["wav_corr_sp"],
                "wav_corr_sil": u_sum["wav_corr_sil"],
                "stat_wav_corr": u_sum["stat_wav_corr"],
                "nonstat_wav_corr": u_sum["nonstat_wav_corr"],
                "clean_gap_db": u_sum["clean_vs_noisy_gap_db"],
                "cls_acc": c_res["accuracy"],
                "cls_f1": c_res["macro_f1"],
                "bin_auroc": c_res["binary_noise_auroc"],
            })

    df_xfer = pd.DataFrame(xfer_rows)
    df_xfer.to_csv(OUT_DIR / "exp4_transfer_matrix.csv", index=False)

    for metric in ["lsd_db", "env_corr", "psd_corr", "wav_sisdr", "wav_corr", "cls_acc"]:
        piv = df_xfer.pivot(index="train_denoiser", columns="test_denoiser", values=metric).round(3)
        print(f"\n=== Transfer Matrix: {metric} ===")
        print(piv.to_string())

    # 3. Multi-denoiser Generalist (trained on ALL denoisers together!)
    print("\n[Exp4B] Training Multi-Denoiser Generalist ...", flush=True)
    tr_g_inp, tr_g_nz, _, tr_g_y, tr_g_d, _ = build_mixed_denoiser_split("train", denoisers, seed=11, per_denoiser_limit=args.gen_per_d)
    va_g_inp, va_g_nz, _, va_g_y, va_g_d, _ = build_mixed_denoiser_split("val", denoisers, seed=12, per_denoiser_limit=80)
    te_g_inp, _, _, te_g_y, te_g_d, _ = build_mixed_denoiser_split("test", denoisers, seed=13, per_denoiser_limit=100)

    gen_u, _ = train_recover_unet(
        tr_g_inp, tr_g_nz, va_g_inp, va_g_nz,
        input_mode="full", epochs=args.unet_epochs, batch_size=args.batch_size, base_ch=max(args.base_ch, 16),
        save_path=CKPT_DIR / "exp4_generalist_unet.pt",
    )
    gen_c, _ = train_classifier(
        tr_g_inp, tr_g_y, va_g_inp, va_g_y,
        num_classes=10, input_mode=args.cls_mode, epochs=args.cls_epochs, base_ch=16,
        save_path=CKPT_DIR / "exp4_generalist_cls.pt",
    )
    gen_rows = []
    for te_d in denoisers:
        te = test_data[te_d]
        te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)
        u_sum, _, _ = evaluate_recover_unet(
            gen_u, te["input"], te["speech"], te["noise"], te["meta"],
            input_mode="full", mean_mag_baseline=mean_mag_base,
        )
        c_res = evaluate_classifier(gen_c, te["input"], te_y, input_mode=args.cls_mode)
        gen_rows.append({
            "test_denoiser": te_d,
            "lsd_db": u_sum["lsd_db"],
            "psd_corr": u_sum["psd_corr"],
            "env_corr": u_sum["env_corr"],
            "logmag_corr_2d": u_sum["logmag_corr_2d"],
            "wav_sisdr": u_sum["wav_sisdr"],
            "wav_corr": u_sum["wav_corr"],
            "cls_acc": c_res["accuracy"],
            "bin_auroc": c_res["binary_noise_auroc"],
        })
    df_gen = pd.DataFrame(gen_rows)
    df_gen.to_csv(OUT_DIR / "exp4_generalist.csv", index=False)
    print("\n=== Generalist (all denoisers) ===")
    print(df_gen.round(3).to_string(index=False))

    # 4. Leave-One-Denoiser-Out (LODO) on unseen denoisers!
    lodo_targets = args.lodo_targets if args.lodo_targets else [
        d for d in ["wiener_dd", "noisereduce_stat", "rnnoise", "deepfilternet", "dns64"] if d in denoisers
    ]
    print(f"\n[Exp4C] Leave-One-Denoiser-Out (LODO) for: {lodo_targets} ...", flush=True)
    lodo_rows = []
    for held_out in lodo_targets:
        others = [d for d in denoisers if d != held_out]
        tr_l_inp, tr_l_nz, _, tr_l_y, _, _ = build_mixed_denoiser_split("train", others, seed=21, per_denoiser_limit=args.gen_per_d)
        va_l_inp, va_l_nz, _, va_l_y, _, _ = build_mixed_denoiser_split("val", others, seed=22, per_denoiser_limit=60)
        print(f"  LODO held_out={held_out} (trained on {len(others)} others) ...", flush=True)
        lu, _ = train_recover_unet(
            tr_l_inp, tr_l_nz, va_l_inp, va_l_nz,
            input_mode="full", epochs=args.unet_epochs, batch_size=args.batch_size, base_ch=args.base_ch,
            verbose=False,
        )
        lc, _ = train_classifier(
            tr_l_inp, tr_l_y, va_l_inp, va_l_y,
            num_classes=10, input_mode=args.cls_mode, epochs=args.cls_epochs, base_ch=16,
            verbose=False,
        )
        te = test_data[held_out]
        te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)
        u_sum, _, _ = evaluate_recover_unet(
            lu, te["input"], te["speech"], te["noise"], te["meta"],
            input_mode="full", mean_mag_baseline=mean_mag_base,
        )
        c_res = evaluate_classifier(lc, te["input"], te_y, input_mode=args.cls_mode)

        # Fetch specialist score on same denoiser for direct comparison
        sp_row = df_xfer[(df_xfer["train_denoiser"] == held_out) & (df_xfer["test_denoiser"] == held_out)].iloc[0]
        row = {
            "held_out": held_out,
            "lodo_lsd": u_sum["lsd_db"], "spec_lsd": float(sp_row["lsd_db"]),
            "lodo_psd_r": u_sum["psd_corr"], "spec_psd_r": float(sp_row["psd_corr"]),
            "lodo_env_r": u_sum["env_corr"], "spec_env_r": float(sp_row["env_corr"]),
            "lodo_lm2d_r": u_sum["logmag_corr_2d"], "spec_lm2d_r": float(sp_row["logmag_corr_2d"]),
            "lodo_sisdr": u_sum["wav_sisdr"], "spec_sisdr": float(sp_row["wav_sisdr"]),
            "lodo_wav_r": u_sum["wav_corr"], "spec_wav_r": float(sp_row["wav_corr"]),
            "lodo_cls_acc": c_res["accuracy"], "spec_cls_acc": float(sp_row["cls_acc"]),
        }
        lodo_rows.append(row)
        print(
            f"    -> LODO vs SPEC on {held_out:18s}: LSD {row['lodo_lsd']:.2f} vs {row['spec_lsd']:.2f} | "
            f"Env_r {row['lodo_env_r']:.3f} vs {row['spec_env_r']:.3f} | "
            f"SI-SDR {row['lodo_sisdr']:.2f} vs {row['spec_sisdr']:.2f} | "
            f"wav_r {row['lodo_wav_r']:.3f} vs {row['spec_wav_r']:.3f} | "
            f"CLS {row['lodo_cls_acc']:.3f} vs {row['spec_cls_acc']:.3f}",
            flush=True,
        )
    df_lodo = pd.DataFrame(lodo_rows)
    df_lodo.to_csv(OUT_DIR / "exp4_lodo.csv", index=False)

    # 5. Denoiser-ID Fingerprinting Classifier (Router feasibility!)
    print("\n[Exp4D] Training Denoiser-ID fingerprinting classifier ...", flush=True)
    did_c, _ = train_classifier(
        tr_g_inp, tr_g_d, va_g_inp, va_g_d,
        num_classes=len(denoisers), input_mode=args.cls_mode, epochs=12, base_ch=16,
        save_path=CKPT_DIR / "exp4_denoiser_id_cls.pt",
    )
    did_res = evaluate_classifier(did_c, te_g_inp, te_g_d, input_mode=args.cls_mode)
    print(f"  Denoiser-ID Acc={did_res['accuracy']:.3f} | MacroF1={did_res['macro_f1']:.3f} (chance={1/len(denoisers):.3f})")
    with open(OUT_DIR / "exp4_denoiser_id.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "denoisers": denoisers,
                "accuracy": did_res["accuracy"],
                "macro_f1": did_res["macro_f1"],
                "confusion_matrix": did_res["confusion_matrix"],
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    print(f"\n[Exp4 complete in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
