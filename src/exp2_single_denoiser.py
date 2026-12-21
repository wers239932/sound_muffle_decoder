"""Phase 2: Single-denoiser recovery + causal ablations (phase, controls, upper/lower bounds).

Tests whether ML can recover noise from a classic "not the best" denoiser (specsub_soft)
across three targets:
  1. Complex waveform reconstruction (SI-SDR, Pearson corr)
  2. Spectrogram / PSD / Envelope reconstruction (LSD, PSD corr, Env corr, 2D log-mag corr)
  3. Noise-type classification (10-class accuracy, Macro-F1, binary noise-vs-clean AUROC)

Crucial causal ablations & sanity controls:
  - input_mode='full' (log_mag + compressed complex + unit phase)
  - input_mode='mag_only' (zero phase information!)
  - input_mode='mag_randphase' (scrambled phase control!)
  - input_mode='phase_only' (ZERO magnitude — pure phase leakage test!)
  - shuffled_target (MUST collapse to chance / baseline — proves zero leakage!)
  - raw_noisy (upper bound before denoising!)
  - clean_speech (lower bound: no noise present at all!)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .train_eval import (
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


def run_variant(
    tag: str,
    denoiser_key: str,
    input_mode: str,
    unet_epochs: int,
    cls_epochs: int,
    base_ch: int = 16,
    batch_size: int = 16,
    shuffled: bool = False,
    save_preds: bool = False,
    skip_unet: bool = False,
) -> dict:
    print(f"\n--- [Exp2] Variant: {tag} (data={denoiser_key}, mode={input_mode}, shuffled={shuffled}) ---", flush=True)
    tr = load_split_arrays("train", denoiser_key)
    va = load_split_arrays("val", denoiser_key)
    te = load_split_arrays("test", denoiser_key)

    tr_y = np.array([m["class_idx"] for m in tr["meta"]], dtype=np.int64)
    va_y = np.array([m["class_idx"] for m in va["meta"]], dtype=np.int64)
    te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)

    mean_mag_base = compute_mean_train_mag_baseline(tr["noise"], tr["meta"])
    res: dict = {"tag": tag, "denoiser_key": denoiser_key, "input_mode": input_mode, "shuffled": shuffled}

    t0 = time.time()
    if not skip_unet:
        unet_path = CKPT_DIR / f"exp2_unet_{tag}.pt"
        unet, hist_u = train_recover_unet(
            tr["input"], tr["noise"], va["input"], va["noise"],
            input_mode=input_mode,
            epochs=unet_epochs,
            batch_size=batch_size,
            base_ch=base_ch,
            save_path=unet_path,
            train_noise_perm=shuffled,
        )
        u_sum, u_rows, preds = evaluate_recover_unet(
            unet, te["input"], te["speech"], te["noise"], te["meta"],
            input_mode=input_mode,
            mean_mag_baseline=mean_mag_base,
            return_preds=save_preds,
        )
        res["unet"] = u_sum
        res["unet_train_sec"] = round(sum(h["sec"] for h in hist_u), 1)
        pd.DataFrame(u_rows).to_csv(OUT_DIR / f"exp2_unet_rows_{tag}.csv", index=False)
        if save_preds and preds is not None:
            pred_dir = ROOT / "results" / "preds"
            pred_dir.mkdir(parents=True, exist_ok=True)
            np.save(pred_dir / f"exp2_{tag}_logmag.npy", preds["logmag"].astype(np.float16))
            np.save(pred_dir / f"exp2_{tag}_wav.npy", preds["wav"].astype(np.float32))
        print(
            f"  UNet test: LSD={u_sum['lsd_db']:.2f}dB (base {u_sum['base_lsd_db']:.2f}) | "
            f"PSD_r={u_sum['psd_corr']:.3f} (base {u_sum['base_psd_corr']:.3f}) | "
            f"Env_r={u_sum['env_corr']:.3f} | 2D_r={u_sum['logmag_corr_2d']:.3f} | "
            f"SI-SDR={u_sum['wav_sisdr']:.2f}dB (sp {u_sum['wav_sisdr_sp']:.2f}, sil {u_sum['wav_sisdr_sil']:.2f}) | "
            f"wav_r={u_sum['wav_corr']:.3f} (sp {u_sum['wav_corr_sp']:.3f}, sil {u_sum['wav_corr_sil']:.3f}) | "
            f"clean_gap={u_sum['clean_vs_noisy_gap_db']:.1f}dB",
            flush=True,
        )

    cls_path = CKPT_DIR / f"exp2_cls_{tag}.pt"
    clf, hist_c = train_classifier(
        tr["input"], tr_y, va["input"], va_y,
        num_classes=10,
        input_mode=input_mode,
        epochs=cls_epochs,
        base_ch=16,
        save_path=cls_path,
        shuffle_labels=shuffled,
    )
    c_res = evaluate_classifier(clf, te["input"], te_y, input_mode=input_mode)
    res["classifier"] = {k: v for k, v in c_res.items() if k != "preds"}
    res["cls_train_sec"] = round(sum(h["sec"] for h in hist_c), 1)
    print(
        f"  CLS  test: Acc={c_res['accuracy']:.3f} | MacroF1={c_res['macro_f1']:.3f} | "
        f"BinAUROC={c_res['binary_noise_auroc']:.3f} (chance=0.100)",
        flush=True,
    )
    res["elapsed_sec"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoiser", default="specsub_soft")
    parser.add_argument("--unet-epochs", type=int, default=16)
    parser.add_argument("--cls-epochs", type=int, default=20)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = args.denoiser
    variants = [
        ("full", d, "full", False, True, False),
        ("mag_only", d, "mag_only", False, False, False),
        ("mag_randphase", d, "mag_randphase", False, False, False),
        ("phase_only", d, "phase_only", False, False, False),
        ("raw_noisy_upper", "raw_noisy", "full", False, True, False),
        ("clean_speech_ctrl", "clean_speech", "full", False, False, True),
        ("shuffled_ctrl", d, "full", True, False, True),
    ]
    if args.only:
        variants = [v for v in variants if v[0] in args.only]

    results = []
    out_json = OUT_DIR / f"exp2_results_{d}.json"
    if out_json.exists() and args.only:
        with open(out_json, "r", encoding="utf-8") as f:
            old = json.load(f)
        results = [r for r in old if r["tag"] not in args.only]

    for tag, dkey, mode, shuf, save_p, skip_u in variants:
        r = run_variant(
            tag=tag,
            denoiser_key=dkey,
            input_mode=mode,
            unet_epochs=args.unet_epochs,
            cls_epochs=args.cls_epochs,
            base_ch=args.base_ch,
            batch_size=args.batch_size,
            shuffled=shuf,
            save_preds=save_p,
            skip_unet=skip_u,
        )
        results.append(r)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\n[Exp2 complete -> {out_json}]")
    # Print compact comparison table
    rows = []
    for r in results:
        row = {"tag": r["tag"], "cls_acc": r["classifier"]["accuracy"], "cls_f1": r["classifier"]["macro_f1"], "bin_auroc": r["classifier"]["binary_noise_auroc"]}
        if "unet" in r:
            u = r["unet"]
            row.update({
                "lsd_db": u["lsd_db"],
                "psd_r": u["psd_corr"],
                "env_r": u["env_corr"],
                "lm2d_r": u["logmag_corr_2d"],
                "si_sdr": u["wav_sisdr"],
                "wav_r": u["wav_corr"],
                "wav_r_sp": u["wav_corr_sp"],
                "wav_r_sil": u["wav_corr_sil"],
                "clean_gap": u["clean_vs_noisy_gap_db"],
            })
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
