"""Bonus Phase 3B: Real-world survival tests (codecs, int16, DF3 atten_lim, neural speech mode).

Uses PyAV (bundled libopus, libmp3lame) so no external ffmpeg is needed.
Tests:
  1. Codec / quantization survival on denoised audio:
     float32 -> int16 -> MP3 128k -> MP3 64k -> Opus 32k -> Opus 16k
     Across classical (specsub_soft) and neural (rnnoise, deepfilternet, dns64),
     measuring BOTH physical oracle leakage AND trained specialist UNet/CLS scores!
  2. DeepFilterNet3 attenuation limit sweep (6, 12, 20, 30, 60, 100 dB)
  3. Trained neural specialist (rnnoise, deepfilternet, dns64) on speech modes
     (silence vs sparse vs natural vs continuous vs half_split)
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch

from .audio_utils import SR, align_length, align_waveform_by_lag
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser, deepfilternet_apply
from .exp1_leakage_probe import analyze_pair
from .exp3_conditions import _load_cls, _load_unet
from .train_eval import (
    compute_mean_train_mag_baseline,
    evaluate_classifier,
    evaluate_recover_unet,
    load_split_arrays,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
OUT_DIR = ROOT / "results" / "metrics"


def encode_decode_codec(wav: np.ndarray, codec_name: str, bit_rate: int, sr: int = SR) -> np.ndarray:
    """Round-trip a 1D float32 mono waveform through Opus/MP3 via PyAV in memory."""
    work_sr = 48000 if codec_name == "libopus" else sr
    if work_sr != sr:
        from .audio_utils import resample_exact
        x = resample_exact(wav, sr, work_sr)
    else:
        x = wav.astype(np.float32)

    container_fmt = "ogg" if codec_name == "libopus" else "mp3"
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=container_fmt) as out_c:
        stream = out_c.add_stream(codec_name, rate=work_sr)
        stream.bit_rate = int(bit_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(x.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = work_sr
        for pkt in stream.encode(frame):
            out_c.mux(pkt)
        for pkt in stream.encode(None):
            out_c.mux(pkt)

    buf.seek(0)
    chunks = []
    with av.open(buf, mode="r", format=container_fmt) as in_c:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in in_c.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros_like(wav)
    y = np.concatenate(chunks).astype(np.float32)
    y = align_length(y, len(wav))
    y, _ = align_waveform_by_lag(y, wav, max_lag=2048)
    return y.astype(np.float32)


def degrade(wav: np.ndarray, kind: str) -> np.ndarray:
    if kind == "float32":
        return wav.astype(np.float32)
    if kind == "int16":
        q = np.clip(np.round(wav * 32767.0), -32768.0, 32767.0)
        return (q / 32767.0).astype(np.float32)
    if kind == "mp3_128k":
        return encode_decode_codec(wav, "libmp3lame", 128_000)
    if kind == "mp3_64k":
        return encode_decode_codec(wav, "libmp3lame", 64_000)
    if kind == "opus_32k":
        return encode_decode_codec(wav, "libopus", 32_000)
    if kind == "opus_16k":
        return encode_decode_codec(wav, "libopus", 16_000)
    raise ValueError(f"Unknown degradation: {kind}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cls_to_idx = {c: i for i, c in enumerate(manifest["classes"])}
    noisy_classes = [c for c in manifest["classes"] if c != "clean"]
    length = 2 * SR

    tr0 = load_split_arrays("train", "specsub_soft")
    mean_mag_base = compute_mean_train_mag_baseline(tr0["noise"], tr0["meta"])

    t0 = time.time()

    # 1. Codec / quantization survival
    target_d = [d for d in ["specsub_soft", "rnnoise", "deepfilternet", "dns64"] if (CKPT_DIR / f"exp4_spec_unet_{d}.pt").exists()]
    if not target_d:
        target_d = ["specsub_soft"]
    codecs = ["float32", "int16", "mp3_128k", "mp3_64k", "opus_32k", "opus_16k"]
    print(f"\n[Exp3B-1] Codec survival on {target_d} x {codecs} ...")
    rng = np.random.default_rng(9100)
    mixes = []
    for cls in noisy_classes:
        for _ in range(4):  # 36 clips
            m = make_mixture(manifest, "test", length=length, snr_db=5.0, rng=rng, speech_mode="natural", force_class=cls)
            m["meta"]["class_idx"] = cls_to_idx[cls]
            mixes.append(m)

    codec_rows = []
    for d in target_d:
        up = CKPT_DIR / f"exp4_spec_unet_{d}.pt"
        cp = CKPT_DIR / f"exp4_spec_cls_{d}.pt"
        if not up.exists():
            up = CKPT_DIR / "exp2_unet_full.pt"
            cp = CKPT_DIR / "exp2_cls_full.pt"
        unet, u_mode = _load_unet(up)
        clf, c_mode = _load_cls(cp)
        base_den = [apply_denoiser(d, m["noisy"]) for m in mixes]
        sp = np.stack([m["speech"] for m in mixes], axis=0)
        nz = np.stack([m["noise"] for m in mixes], axis=0)
        metas = [m["meta"] for m in mixes]
        labels = np.array([m["meta"]["class_idx"] for m in mixes], dtype=np.int64)

        for ck in codecs:
            deg = [degrade(x, ck) for x in base_den]
            # Physics check
            phys = [analyze_pair(m["noisy"], m["speech"], m["noise"], xh) for m, xh in zip(mixes, deg)]
            phys_ph = float(np.nanmean([p["phase_quad_corr"] for p in phys]))
            phys_or = float(np.nanmean([p["oracle_all_corr"] for p in phys]))
            inp = np.stack(deg, axis=0)
            u_sum, _, _ = evaluate_recover_unet(unet, inp, sp, nz, metas, input_mode=u_mode, mean_mag_baseline=mean_mag_base)
            c_res = evaluate_classifier(clf, inp, labels, input_mode=c_mode)
            row = {
                "denoiser": d, "codec": ck,
                "phys_oracle_r": phys_or, "phys_phase_quad_r": phys_ph,
                "lsd_db": u_sum["lsd_db"], "psd_corr": u_sum["psd_corr"],
                "env_corr": u_sum["env_corr"], "logmag_corr_2d": u_sum["logmag_corr_2d"],
                "wav_sisdr": u_sum["wav_sisdr"], "wav_corr": u_sum["wav_corr"],
                "cls_acc": c_res["accuracy"],
            }
            codec_rows.append(row)
            print(
                f"  {d:14s} {ck:9s} | phys_r={phys_or:.3f} ph_r={phys_ph:.3f} | "
                f"LSD={row['lsd_db']:.2f} Env_r={row['env_corr']:.3f} wav_r={row['wav_corr']:.3f} CLS={row['cls_acc']:.3f}",
                flush=True,
            )
    pd.DataFrame(codec_rows).to_csv(OUT_DIR / "exp3b_codec_survival.csv", index=False)

    # 2. DeepFilterNet3 attenuation limit sweep
    if (CKPT_DIR / "exp4_spec_unet_deepfilternet.pt").exists():
        print("\n[Exp3B-2] DeepFilterNet3 attenuation-limit sweep (6..100 dB) ...")
        unet_df, u_mode_df = _load_unet(CKPT_DIR / "exp4_spec_unet_deepfilternet.pt")
        clf_df, c_mode_df = _load_cls(CKPT_DIR / "exp4_spec_cls_deepfilternet.pt")
        sp = np.stack([m["speech"] for m in mixes], axis=0)
        nz = np.stack([m["noise"] for m in mixes], axis=0)
        metas = [m["meta"] for m in mixes]
        labels = np.array([m["meta"]["class_idx"] for m in mixes], dtype=np.int64)
        df_rows = []
        for lim in [6.0, 12.0, 20.0, 30.0, 60.0, 100.0]:
            den = [deepfilternet_apply(m["noisy"], SR, atten_lim_db=lim) for m in mixes]
            phys = [analyze_pair(m["noisy"], m["speech"], m["noise"], xh) for m, xh in zip(mixes, den)]
            inp = np.stack(den, axis=0)
            u_sum, _, _ = evaluate_recover_unet(unet_df, inp, sp, nz, metas, input_mode=u_mode_df, mean_mag_baseline=mean_mag_base)
            c_res = evaluate_classifier(clf_df, inp, labels, input_mode=c_mode_df)
            row = {
                "atten_lim_db": lim,
                "speech_sisdr_delta": float(np.nanmean([p["speech_sisdr_delta"] for p in phys])),
                "proj_gain_sp": float(np.nanmean([p["proj_gain_db_sp"] for p in phys])),
                "proj_gain_sil": float(np.nanmean([p["proj_gain_db_sil"] for p in phys])),
                "phys_oracle_r": float(np.nanmean([p["oracle_all_corr"] for p in phys])),
                "lsd_db": u_sum["lsd_db"], "psd_corr": u_sum["psd_corr"],
                "env_corr": u_sum["env_corr"], "wav_sisdr": u_sum["wav_sisdr"],
                "wav_corr": u_sum["wav_corr"], "cls_acc": c_res["accuracy"],
            }
            df_rows.append(row)
            print(
                f"  DF3 lim={lim:5.1f}dB | dSI-SDR={row['speech_sisdr_delta']:+.2f} | "
                f"g_sp={row['proj_gain_sp']:.1f} g_sil={row['proj_gain_sil']:.1f} | "
                f"LSD={row['lsd_db']:.2f} Env_r={row['env_corr']:.3f} wav_r={row['wav_corr']:.3f} CLS={row['cls_acc']:.3f}",
                flush=True,
            )
        pd.DataFrame(df_rows).to_csv(OUT_DIR / "exp3b_df3_atten_lim.csv", index=False)

    # 3. Neural speech-mode sweep (using trained specialist per neural denoiser!)
    neural_d = [d for d in ["rnnoise", "deepfilternet", "dns64"] if (CKPT_DIR / f"exp4_spec_unet_{d}.pt").exists()]
    if neural_d:
        print(f"\n[Exp3B-3] Neural ML speech-mode sweep on {neural_d} ...")
        modes = ["silence", "sparse", "natural", "continuous", "half_split"]
        nm_rows = []
        for mode in modes:
            rng_m = np.random.default_rng(9500 + modes.index(mode))
            mm = []
            for cls in noisy_classes:
                for _ in range(4):
                    m = make_mixture(manifest, "test", length=length, snr_db=5.0, rng=rng_m, speech_mode=mode, force_class=cls)
                    m["meta"]["class_idx"] = cls_to_idx[cls]
                    mm.append(m)
            sp = np.stack([m["speech"] for m in mm], axis=0)
            nz = np.stack([m["noise"] for m in mm], axis=0)
            metas = [m["meta"] for m in mm]
            labels = np.array([m["meta"]["class_idx"] for m in mm], dtype=np.int64)
            for d in neural_d:
                unet, u_mode = _load_unet(CKPT_DIR / f"exp4_spec_unet_{d}.pt")
                clf, c_mode = _load_cls(CKPT_DIR / f"exp4_spec_cls_{d}.pt")
                den = [apply_denoiser(d, m["noisy"]) for m in mm]
                inp = np.stack(den, axis=0)
                u_sum, _, _ = evaluate_recover_unet(unet, inp, sp, nz, metas, input_mode=u_mode, mean_mag_baseline=mean_mag_base)
                c_res = evaluate_classifier(clf, inp, labels, input_mode=c_mode)
                row = {
                    "denoiser": d, "mode": mode,
                    "speech_cov": float(np.mean([m["meta"]["speech_coverage"] for m in mm])),
                    "lsd_db": u_sum["lsd_db"], "psd_corr": u_sum["psd_corr"],
                    "env_corr": u_sum["env_corr"], "logmag_corr_2d": u_sum["logmag_corr_2d"],
                    "wav_sisdr": u_sum["wav_sisdr"], "wav_corr": u_sum["wav_corr"],
                    "wav_corr_sp": u_sum["wav_corr_sp"], "wav_corr_sil": u_sum["wav_corr_sil"],
                    "cls_acc": c_res["accuracy"],
                }
                nm_rows.append(row)
                print(
                    f"  {d:14s} {mode:11s} | LSD={row['lsd_db']:.2f} PSD_r={row['psd_corr']:.3f} "
                    f"Env_r={row['env_corr']:.3f} wav_r={row['wav_corr']:.3f} CLS={row['cls_acc']:.3f}",
                    flush=True,
                )
        pd.DataFrame(nm_rows).to_csv(OUT_DIR / "exp3b_neural_speech_mode.csv", index=False)

    print(f"\n[Exp3B complete in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
