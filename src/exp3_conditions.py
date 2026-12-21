"""Phase 3: Conditions, regimes, and failure-limit sweeps.

Tests the exact conditions under which noise recovery works vs collapses:
  1. Speech coverage / overlap (silence vs sparse vs natural vs continuous vs half_split)
     - Directly tests user's hypothesis: "person must be speaking during the noise"
  2. Suppression floor sweep (-6, -12, -20, -26, -40, -60, -inf dB) x phase (keep vs random)
  3. Input SNR sweep (-10, -5, 0, 5, 10, 15, 20, 30 dB)
  4. Per-class & stationary vs non-stationary breakdown
  5. Single background speaker (second talker) test
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio_utils import SR, frame_vad
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser, spectral_subtraction
from .models import NoiseClassifierCNN, NoiseRecoverUNet
from .train_eval import (
    compute_mean_train_mag_baseline,
    evaluate_classifier,
    evaluate_recover_unet,
    load_split_arrays,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
OUT_DIR = ROOT / "results" / "metrics"


def _load_unet(path: Path) -> tuple[NoiseRecoverUNet, str]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    mode = ck["input_mode"]
    in_ch = {"full": 5, "mag_only": 1, "mag_randphase": 3, "phase_only": 2}[mode]
    m = NoiseRecoverUNet(in_ch=in_ch, base_ch=ck["base_ch"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, mode


def _load_cls(path: Path) -> tuple[NoiseClassifierCNN, str]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    mode = ck["input_mode"]
    in_ch = {"full": 5, "mag_only": 1, "mag_randphase": 3, "phase_only": 2}[mode]
    m = NoiseClassifierCNN(in_ch=in_ch, num_classes=ck["num_classes"], base_ch=ck["base_ch"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, mode


def _eval_batch(
    unet: NoiseRecoverUNet,
    cls_model: NoiseClassifierCNN,
    input_mode: str,
    mixtures: list[dict],
    denoised_list: list[np.ndarray],
    mean_mag_base: np.ndarray,
) -> tuple[dict, list[dict]]:
    inp = np.stack(denoised_list, axis=0)
    sp = np.stack([m["speech"] for m in mixtures], axis=0)
    nz = np.stack([m["noise"] for m in mixtures], axis=0)
    metas = [m["meta"] for m in mixtures]
    # Note: map unknown classes (like single_bg_speaker) to babble idx=9
    labels = np.array([m["meta"].get("class_idx", 9) for m in mixtures], dtype=np.int64)
    u_sum, u_rows, _ = evaluate_recover_unet(
        unet, inp, sp, nz, metas, input_mode=input_mode, mean_mag_baseline=mean_mag_base,
    )
    c_res = evaluate_classifier(cls_model, inp, labels, input_mode=input_mode)
    u_sum["cls_acc"] = c_res["accuracy"]
    u_sum["cls_f1"] = c_res["macro_f1"]
    return u_sum, u_rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cls_to_idx = {c: i for i, c in enumerate(manifest["classes"])}
    noisy_classes = [c for c in manifest["classes"] if c != "clean"]
    length = 2 * SR

    # Compute mean train baseline once
    tr = load_split_arrays("train", "specsub_soft")
    mean_mag_base = compute_mean_train_mag_baseline(tr["noise"], tr["meta"])

    unet, u_mode = _load_unet(CKPT_DIR / "exp2_unet_full.pt")
    clf, c_mode = _load_cls(CKPT_DIR / "exp2_cls_full.pt")
    assert u_mode == c_mode == "full"

    # Also load mag_only UNet for floor x phase comparison
    unet_mag_path = CKPT_DIR / "exp2_unet_mag_only.pt"
    unet_mag = _load_unet(unet_mag_path)[0] if unet_mag_path.exists() else None

    t0 = time.time()

    # 3A: Speech-mode / overlap sweep (test across specsub_soft, and also check specsub_hard if trained)
    print("\n[Exp3A] Speech-mode / overlap sweep (SNR=5 dB, 9 classes x 6 clips = 54 per mode) ...")
    modes = ["silence", "sparse", "natural", "continuous", "half_split"]
    mode_rows = []
    for mode in modes:
        rng = np.random.default_rng(5000 + modes.index(mode))
        mixes = []
        for cls in noisy_classes:
            for _ in range(6):
                m = make_mixture(manifest, "test", length=length, snr_db=5.0, rng=rng, speech_mode=mode, force_class=cls)
                m["meta"]["class_idx"] = cls_to_idx[cls]
                mixes.append(m)
        den = [apply_denoiser("specsub_soft", m["noisy"]) for m in mixes]
        summ, detail = _eval_batch(unet, clf, "full", mixes, den, mean_mag_base)
        summ["mode"] = mode
        summ["mean_speech_cov"] = float(np.mean([m["meta"]["speech_coverage"] for m in mixes]))
        # Specifically for half_split, compute 1st half (silence) vs 2nd half (speech) separately!
        if mode == "half_split":
            summ["half_sil_lsd"] = summ["lsd_sil_db"]
            summ["half_sp_lsd"] = summ["lsd_sp_db"]
            summ["half_sil_wav_r"] = summ["wav_corr_sil"]
            summ["half_sp_wav_r"] = summ["wav_corr_sp"]
        mode_rows.append(summ)
        print(
            f"  mode={mode:11s} cov={summ['mean_speech_cov']:.2f} | "
            f"LSD={summ['lsd_db']:.2f} (sp {summ['lsd_sp_db']:.2f}, sil {summ['lsd_sil_db']:.2f}) | "
            f"PSD_r={summ['psd_corr']:.3f} Env_r={summ['env_corr']:.3f} | "
            f"SI-SDR={summ['wav_sisdr']:.2f} wav_r={summ['wav_corr']:.3f} "
            f"(sp {summ['wav_corr_sp']:.3f}, sil {summ['wav_corr_sil']:.3f}) | CLS={summ['cls_acc']:.3f}",
            flush=True,
        )
    pd.DataFrame(mode_rows).to_csv(OUT_DIR / "exp3_speech_mode.csv", index=False)

    # 3B: SNR sweep
    print("\n[Exp3B] Input SNR sweep (-10 to +30 dB, 9 classes x 6 clips = 54 per SNR) ...")
    snrs = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    base_mix_specs = []
    rng_snr = np.random.default_rng(6001)
    for cls in noisy_classes:
        for _ in range(6):
            # Generate once at 0 dB, rescale speech/noise for exact paired SNR sweep!
            m0 = make_mixture(manifest, "test", length=length, snr_db=0.0, rng=rng_snr, speech_mode="natural", force_class=cls)
            m0["meta"]["class_idx"] = cls_to_idx[cls]
            base_mix_specs.append(m0)

    snr_rows = []
    for snr_db in snrs:
        mixes = []
        gain = 10.0 ** (-snr_db / 20.0)
        for m0 in base_mix_specs:
            s = m0["speech"].copy()
            n = m0["noise"].copy() * gain
            y = s + n
            pk = float(np.max(np.abs(y)))
            if pk > 0.99:
                sc = 0.99 / pk
                s *= sc; n *= sc; y *= sc
            meta = dict(m0["meta"])
            meta["snr_db"] = snr_db
            mixes.append({"noisy": y, "speech": s, "noise": n, "meta": meta})
        den = [apply_denoiser("specsub_soft", m["noisy"]) for m in mixes]
        summ, _ = _eval_batch(unet, clf, "full", mixes, den, mean_mag_base)
        summ["snr_db"] = snr_db
        snr_rows.append(summ)
        print(
            f"  SNR={snr_db:+5.1f} dB | LSD={summ['lsd_db']:.2f} (base {summ['base_lsd_db']:.2f}) | "
            f"PSD_r={summ['psd_corr']:.3f} Env_r={summ['env_corr']:.3f} | "
            f"SI-SDR={summ['wav_sisdr']:.2f} wav_r={summ['wav_corr']:.3f} | CLS={summ['cls_acc']:.3f}",
            flush=True,
        )
    pd.DataFrame(snr_rows).to_csv(OUT_DIR / "exp3_snr_sweep.csv", index=False)

    # 3C: Floor sweep x Phase mode (using SAME 54 clips at SNR=5 dB!)
    print("\n[Exp3C] Suppression floor sweep x Phase mode (SNR=5 dB) ...")
    rng_fl = np.random.default_rng(7001)
    fl_mixes = []
    for cls in noisy_classes:
        for _ in range(6):
            m = make_mixture(manifest, "test", length=length, snr_db=5.0, rng=rng_fl, speech_mode="natural", force_class=cls)
            m["meta"]["class_idx"] = cls_to_idx[cls]
            fl_mixes.append(m)

    fl_rows = []
    for floor_db, beta in [(-6, 0.5), (-12, 0.25), (-20, 0.1), (-26, 0.05), (-34, 0.02), (-40, 0.01), (-60, 0.001), (-120, 0.0)]:
        for ph_mode in ["keep", "random"]:
            den = [
                spectral_subtraction(m["noisy"], SR, alpha=1.8, beta=beta, smooth_gain=(beta > 0), phase_mode=ph_mode, rng_seed=i)
                for i, m in enumerate(fl_mixes)
            ]
            summ, _ = _eval_batch(unet, clf, "full", fl_mixes, den, mean_mag_base)
            summ["floor_db"] = floor_db
            summ["beta"] = beta
            summ["phase_mode"] = ph_mode
            if unet_mag is not None and ph_mode == "keep":
                inp = np.stack(den, axis=0)
                sp = np.stack([m["speech"] for m in fl_mixes], axis=0)
                nz = np.stack([m["noise"] for m in fl_mixes], axis=0)
                metas = [m["meta"] for m in fl_mixes]
                um_sum, _, _ = evaluate_recover_unet(unet_mag, inp, sp, nz, metas, input_mode="mag_only")
                summ["mag_only_lsd"] = um_sum["lsd_db"]
                summ["mag_only_wav_corr"] = um_sum["wav_corr"]
                summ["mag_only_sisdr"] = um_sum["wav_sisdr"]
            fl_rows.append(summ)
            print(
                f"  floor={floor_db:4d}dB ph={ph_mode:6s} | LSD={summ['lsd_db']:.2f} "
                f"PSD_r={summ['psd_corr']:.3f} Env_r={summ['env_corr']:.3f} | "
                f"SI-SDR={summ['wav_sisdr']:.2f} wav_r={summ['wav_corr']:.3f} | CLS={summ['cls_acc']:.3f}",
                flush=True,
            )
    pd.DataFrame(fl_rows).to_csv(OUT_DIR / "exp3_floor_phase_sweep.csv", index=False)

    # 3D: Single background speaker (second talker) test!
    print("\n[Exp3D] Single background speaker test (20 clips, SNR=0 & 5 dB) ...")
    bg_rows = []
    for snr_db in [0.0, 5.0, 10.0]:
        rng_bg = np.random.default_rng(8000 + int(snr_db))
        bg_mix = [
            make_mixture(manifest, "test", length=length, snr_db=snr_db, rng=rng_bg, speech_mode="natural", force_class="single_bg_speaker")
            for _ in range(20)
        ]
        for m in bg_mix:
            m["meta"]["class_idx"] = cls_to_idx["babble"]
        den = [apply_denoiser("specsub_soft", m["noisy"]) for m in bg_mix]
        summ, _ = _eval_batch(unet, clf, "full", bg_mix, den, mean_mag_base)
        summ["snr_db"] = snr_db
        bg_rows.append(summ)
        print(
            f"  2nd speaker SNR={snr_db:+4.1f}dB | LSD={summ['lsd_db']:.2f} PSD_r={summ['psd_corr']:.3f} "
            f"Env_r={summ['env_corr']:.3f} SI-SDR={summ['wav_sisdr']:.2f} wav_r={summ['wav_corr']:.3f}",
            flush=True,
        )
    pd.DataFrame(bg_rows).to_csv(OUT_DIR / "exp3_second_speaker.csv", index=False)

    # 3E: Per-class breakdown from exp2 full test rows
    rows_csv = OUT_DIR / "exp2_unet_rows_full.csv"
    if rows_csv.exists():
        df = pd.read_csv(rows_csv)
        df_nz = df[df["class"] != "clean"]
        by_cls = df_nz.groupby("class")[
            ["lsd_db", "base_lsd_db", "psd_corr", "base_psd_corr", "env_corr", "logmag_corr_2d", "wav_sisdr", "wav_corr", "wav_corr_sp", "wav_corr_sil"]
        ].mean().round(3)
        by_cls.to_csv(OUT_DIR / "exp3_by_class_specsub_soft.csv")
        print("\n=== Per-class breakdown (specsub_soft, 30 test clips/class) ===")
        print(by_cls.to_string())

    print(f"\n[Exp3 complete in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
