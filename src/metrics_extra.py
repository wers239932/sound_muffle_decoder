"""Shared honest evaluation metrics & common-scale WAV export utilities (Phase 9+).

Always includes:
  - Joint least-squares fit with legacy N/S/Garb and signed cross energy
  - True scale-aware `SDR_true` (dB) and scale-invariant `SI_SDR_n` (dB)
  - `N>S` (% of clips closer to noise/bg-voice than foreground speech)
  - `env_r`, `gap_supp_dB`, `wav_LSD`, `clean_rms_dB`, `clean_gap_dB`
  - Baseline comparison helpers: `denoised_in` AND `oracle_sub = denoised_in - alpha * s_fg`
  - Optional `STOI` intelligibility (uses `pystoi` if installed, else NaN cleanly)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .audio_utils import (
    SR,
    frame_energy_db,
    log_spectral_distance,
    measure_effective_snr_db,
    pearson_corr,
    si_sdr,
    snr_bucket,
    stft_np,
)

try:
    from pystoi import stoi as _pystoi_fn
    _HAS_PYSTOI = True
except Exception:
    _pystoi_fn = None
    _HAS_PYSTOI = False

BG_VOICE_CLASSES = ["distant_voice", "loudspeaker_voice", "single_bg_speaker"]


def stoi_safe(ref: np.ndarray, est: np.ndarray, sr: int = SR) -> float:
    if not _HAS_PYSTOI:
        return float("nan")
    n = min(len(ref), len(est))
    if n < sr // 4 or float(np.mean(ref[:n] ** 2)) < 1e-10 or float(np.mean(est[:n] ** 2)) < 1e-10:
        return float("nan")
    try:
        return float(_pystoi_fn(ref[:n].astype(np.float64), est[:n].astype(np.float64), sr, extended=False))
    except Exception:
        return float("nan")


def decomp_np(
    rec: np.ndarray, sp: np.ndarray, nz: np.ndarray, *, diagnostics: dict | None = None
) -> tuple[float, float, float, float]:
    """Return historical N/S/Garb and SDR. Only the residual is orthogonal
    to both sources. For nonzero output, add proj_cross_pct to balance energy.
    The optional diagnostic coefficients are signed linear amplitude gains.
    """
    n = min(len(rec), len(sp), len(nz))
    y = rec[:n] - np.mean(rec[:n])
    yn = float(np.dot(y, y))
    v = nz[:n] - np.mean(nz[:n])
    vn = float(np.dot(v, v))
    if yn < 1e-12:
        if diagnostics is not None:
            diagnostics.update(coef_n=0.0, coef_s=0.0, proj_cross_pct=0.0,
                               proj_cond=np.nan, proj_balance_pct=np.nan)
        return 0.0, 0.0, 0.0, 0.0
    s = sp[:n] - np.mean(sp[:n])
    sn = float(np.dot(s, s))
    if sn < 1e-12:
        c_v = float(np.dot(v, y) / (vn + 1e-12))
        p_n = c_v * v
        resid = y - p_n
        e_n = float(np.dot(p_n, p_n) / yn)
        e_s = 0.0
        e_g = float(np.dot(resid, resid) / yn)
        if diagnostics is not None:
            diagnostics.update(coef_n=c_v, coef_s=0.0, proj_cross_pct=0.0, proj_cond=np.inf)
    else:
        A = np.stack([v, s], axis=1)
        c, _, rank, sigma = np.linalg.lstsq(A, y, rcond=None)
        p_n = c[0] * v
        p_s = c[1] * s
        resid = y - A @ c
        e_n = float(np.dot(p_n, p_n) / yn)
        e_s = float(np.dot(p_s, p_s) / yn)
        e_g = float(np.dot(resid, resid) / yn)
        if diagnostics is not None:
            diagnostics.update(
                coef_n=float(c[0]), coef_s=float(c[1]),
                proj_cross_pct=200.0 * float(np.dot(p_n, p_s)) / yn,
                proj_cond=float(sigma[0] / sigma[-1]) if rank == 2 else np.inf,
            )
    if diagnostics is not None:
        diagnostics["proj_balance_pct"] = 100.0 * (e_n + e_s + e_g) + diagnostics["proj_cross_pct"]
    err = y - v
    sdr = 10.0 * np.log10((vn + 1e-12) / (float(np.dot(err, err)) + 1e-12))
    return 100.0 * e_n, 100.0 * e_s, 100.0 * e_g, float(np.clip(sdr, -40.0, 40.0))


def oracle_sub_np(denoised: np.ndarray, speech: np.ndarray) -> np.ndarray:
    """Linear oracle subtraction `x_hat - alpha * s_fg` (physical upper bound for Stage 1)."""
    s = speech - np.mean(speech)
    sp = float(np.dot(s, s))
    if sp < 1e-10:
        return denoised.copy()
    alpha = float(np.clip(np.dot(denoised - np.mean(denoised), s) / sp, 0.0, 1.5))
    return (denoised - alpha * speech).astype(np.float32)


def gap_supp_db_np(rec: np.ndarray, nz: np.ndarray) -> float:
    en_n = frame_energy_db(nz)
    en_r = frame_energy_db(rec)
    pk = np.percentile(en_n, 90)
    act = en_n >= pk - 10
    qui = en_n <= pk - 25
    if act.sum() >= 3 and qui.sum() >= 3:
        return float(np.mean(en_r[act]) - np.mean(en_r[qui]))
    return float("nan")


def bucket_for_class(cls: str) -> str:
    if cls in BG_VOICE_CLASSES or cls == "babble":
        return cls
    if cls == "clean":
        return "clean"
    return "non_voice"


def clean_window_stats(pred: np.ndarray) -> dict[str, float]:
    """Per-clip RMS in consecutive 20 ms windows, including a short final window."""
    x = np.asarray(pred, dtype=np.float64)
    width = SR // 50
    starts = np.arange(0, len(x), width)
    power = np.add.reduceat(x * x, starts) / np.minimum(width, len(x) - starts)
    p95, peak = np.percentile(np.sqrt(power), [95, 100])
    return {
        "clean_p95_20ms_db": float(20 * np.log10(p95 + 1e-12)),
        "clean_max_20ms_db": float(20 * np.log10(peak + 1e-12)),
    }


def evaluate_predictions_df(
    preds: np.ndarray,
    speech: np.ndarray,
    noise: np.ndarray,
    meta: list[dict],
    denoiser: str,
    model_tag: str,
    compute_stoi: bool = False,
) -> pd.DataFrame:
    """Compute per-clip DataFrame with honest decomposition, SNR buckets, and clean RMS."""
    rows = []
    for i, m in enumerate(meta):
        cls = m["class"]
        bucket = bucket_for_class(cls)
        rms_p_db = float(20.0 * np.log10(np.sqrt(np.mean(preds[i] ** 2)) + 1e-8))
        if cls == "clean":
            rows.append({
                "denoiser": denoiser,
                "model": model_tag,
                "bucket": "clean",
                "class": cls,
                "snr_db": 100.0,
                "snr_act_db": 100.0,
                "snr_bucket": "clean",
                "rms_db": rms_p_db,
                **clean_window_stats(preds[i]),
                "rms_vs_n_db": np.nan,
                "proj_gn_db": np.nan,
                "N%": np.nan,
                "S%": np.nan,
                "Garb%": np.nan,
                "SDR": np.nan,
                "SI_SDR_n": np.nan,
                "N>S": np.nan,
                "r_n": np.nan,
                "r_s": np.nan,
                "env_r": np.nan,
                "gap_supp_dB": np.nan,
                "LSD": np.nan,
                "STOI": np.nan,
            })
            continue

        diagnostics = {}
        en, es, eg, sdr = decomp_np(preds[i], speech[i], noise[i], diagnostics=diagnostics)
        sn = si_sdr(preds[i], noise[i])
        ss = si_sdr(preds[i], speech[i])
        env = pearson_corr(frame_energy_db(preds[i]), frame_energy_db(noise[i]))
        gap = gap_supp_db_np(preds[i], noise[i])
        lsd = log_spectral_distance(np.abs(stft_np(preds[i]))[:256], np.abs(stft_np(noise[i]))[:256])
        v = noise[i] - np.mean(noise[i])
        y = preds[i] - np.mean(preds[i])
        vn = float(np.dot(v, v))
        rn_rms = float(np.sqrt(np.mean(noise[i] ** 2)))
        rp_rms = float(np.sqrt(np.mean(preds[i] ** 2)))
        rms_vs_n = float(20.0 * np.log10((rp_rms + 1e-8) / (rn_rms + 1e-8)))
        gn = max(float(np.dot(y, v) / (vn + 1e-12)), 1e-5)
        proj_gn_db = float(20.0 * np.log10(gn))
        snr_full, snr_act = measure_effective_snr_db(speech[i], noise[i])
        st_val = stoi_safe(noise[i], preds[i]) if (compute_stoi and bucket != "non_voice") else float("nan")

        rows.append({
            "denoiser": denoiser,
            "model": model_tag,
            "bucket": bucket,
            "class": cls,
            "snr_db": float(m["snr_db"]),
            "snr_act_db": snr_act,
            "snr_bucket": snr_bucket(float(m["snr_db"])),
            "rms_db": rms_p_db,
            "rms_vs_n_db": rms_vs_n,
            "proj_gn_db": proj_gn_db,
            "N%": en,
            "S%": es,
            "Garb%": eg,
            **diagnostics,
            "SDR": sdr,
            "SI_SDR_n": sn,
            "N>S": 100.0 * float(sn > ss),
            "r_n": pearson_corr(preds[i], noise[i]),
            "r_s": abs(pearson_corr(preds[i], speech[i])),
            "env_r": env,
            "gap_supp_dB": gap,
            "LSD": lsd,
            "STOI": st_val,
        })
    return pd.DataFrame(rows)


def summarize_metrics_df(
    df: pd.DataFrame, group_cols: list[str], *, decimals: int | None = 2
) -> pd.DataFrame:
    """Use decimals=None for selection. Keep historical rounding for display."""
    cols = ["N%", "S%", "Garb%", "SDR", "SI_SDR_n", "N>S", "r_n", "r_s", "env_r", "gap_supp_dB", "LSD", "rms_vs_n_db", "proj_gn_db", "STOI"]
    present = [c for c in cols if c in df.columns]
    noisy = df[df["bucket"] != "clean"]
    if decimals is None:
        # pandas mean skips NaNs. A failed clip must not silently improve selection.
        for col in ("N%", "S%", "SDR"):
            if col in noisy and not np.isfinite(noisy[col].to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite validation metric: {col}")
    summ = noisy.groupby(group_cols)[present].mean()
    return summ if decimals is None else summ.round(decimals)


def clean_gap_from_df(df: pd.DataFrame) -> float:
    cl = df[df["bucket"] == "clean"]["rms_db"]
    nz = df[df["bucket"] != "clean"]["rms_db"]
    if len(cl) == 0 or len(nz) == 0:
        return float("nan")
    return float(nz.mean() - cl.mean())


def save_honest_wav(path: Path, x: np.ndarray, common_scale: float, max_boost_db: float | None = None) -> None:
    """Save WAV using honest common gain scale (optional capped boost only for preview copies)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    y = x.astype(np.float32) * common_scale
    if max_boost_db is not None:
        pk = float(np.max(np.abs(y)))
        if pk > 1e-6 and pk < 0.85:
            max_gain = 10.0 ** (max_boost_db / 20.0)
            y = y * min(0.85 / pk, max_gain)
    sf.write(str(path), np.clip(y, -0.99, 0.99), SR)
