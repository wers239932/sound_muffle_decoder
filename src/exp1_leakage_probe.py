"""Phase 1: Physics & information-theoretic leakage probe across denoisers.

Before training any ML model, measure EXACTLY what information about the removed
noise `n` physically survives inside the denoised signal `x_hat`:
  1. Attenuation floor in silence vs active speech frames
  2. Oracle-speech-subtracted residual (linear upper bound on waveform recovery)
  3. Pure phase preservation & quadrature phase leakage
  4. Magnitude distortion / gain-scar correlation with |N|
  5. Direct A/B comparison across speech modes (silence vs sparse vs natural vs continuous vs half_split)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .audio_utils import (
    SR,
    frame_energy_db,
    frame_vad,
    log_spectral_distance,
    pearson_corr,
    psd_corr,
    si_sdr,
    stft_np,
)
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser, get_available_denoisers

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "metrics"


def _frame_mask_to_samples(mask: np.ndarray, n_samples: int, hop: int = 128) -> np.ndarray:
    """Expand per-frame boolean mask to sample-level boolean mask."""
    idx = np.clip(np.arange(n_samples) // hop, 0, len(mask) - 1)
    return mask[idx]


def analyze_pair(
    noisy: np.ndarray,
    speech: np.ndarray,
    noise: np.ndarray,
    denoised: np.ndarray,
) -> dict[str, float]:
    """Compute physical leakage diagnostics for one (noisy, speech, noise, denoised) tuple."""
    n = len(noisy)
    # Specs
    Y = stft_np(noisy)
    S = stft_np(speech)
    N = stft_np(noise)
    X = stft_np(denoised)

    mag_Y = np.abs(Y)
    mag_S = np.abs(S)
    mag_N = np.abs(N)
    mag_X = np.abs(X)

    ph_Y = np.angle(Y)
    ph_S = np.angle(S)
    ph_N = np.angle(N)
    ph_X = np.angle(X)

    vad_f = frame_vad(speech, rel_thresh_db=-26.0)
    sil_f = ~vad_f
    vad_s = _frame_mask_to_samples(vad_f, n)
    sil_s = ~vad_s

    # Overall denoiser efficacy
    speech_sisdr_in = si_sdr(noisy, speech)
    speech_sisdr_out = si_sdr(denoised, speech)

    # Optimal scalar fit of clean speech inside denoised (oracle speech subtraction!)
    s_pow = float(np.dot(speech, speech))
    if s_pow > 1e-10:
        alpha = float(np.dot(denoised, speech) / s_pow)
        # Keep alpha in sensible range [0, 1.5]
        alpha = float(np.clip(alpha, 0.0, 1.5))
    else:
        alpha = 0.0
    resid = denoised - alpha * speech
    R = stft_np(resid)
    mag_R = np.abs(R)

    # Attenuation of true noise component (estimated via projection difference on silence / oracle resid)
    n_pow_sil = float(np.mean(noise[sil_s] ** 2)) if sil_s.any() else 0.0
    r_pow_sil = float(np.mean(resid[sil_s] ** 2)) if sil_s.any() else 0.0
    n_pow_sp = float(np.mean(noise[vad_s] ** 2)) if vad_s.any() else 0.0
    r_pow_sp = float(np.mean(resid[vad_s] ** 2)) if vad_s.any() else 0.0

    # Better estimate of actual residual noise gain in speech bins via projection onto true noise!
    def _proj_gain_db(sig: np.ndarray, ref: np.ndarray) -> float:
        rp = float(np.dot(ref, ref))
        if rp < 1e-12:
            return float("nan")
        g = float(np.dot(sig, ref) / rp)
        if abs(g) < 1e-6:
            return -120.0
        return float(20.0 * np.log10(abs(g)))

    gain_db_all = _proj_gain_db(resid, noise)
    gain_db_sp = _proj_gain_db(resid[vad_s], noise[vad_s]) if vad_s.any() else float("nan")
    gain_db_sil = _proj_gain_db(resid[sil_s], noise[sil_s]) if sil_s.any() else float("nan")

    # Noise power attenuation (energy ratio, catches unaligned/hallucinated residual too)
    atten_sil_db = float(10.0 * np.log10((r_pow_sil + 1e-12) / (n_pow_sil + 1e-12))) if n_pow_sil > 1e-10 else float("nan")
    atten_sp_db = float(10.0 * np.log10((r_pow_sp + 1e-12) / (n_pow_sp + 1e-12))) if n_pow_sp > 1e-10 else float("nan")

    # Direct vs Oracle residual waveform & spectral metrics
    direct_corr = pearson_corr(denoised, noise)
    direct_sisdr = si_sdr(denoised, noise)
    direct_psd_corr = psd_corr(mag_X, mag_N)

    oracle_all_corr = pearson_corr(resid, noise)
    oracle_all_sisdr = si_sdr(resid, noise)
    oracle_sp_corr = pearson_corr(resid[vad_s], noise[vad_s]) if vad_s.sum() > 256 else float("nan")
    oracle_sp_sisdr = si_sdr(resid[vad_s], noise[vad_s]) if vad_s.sum() > 256 else float("nan")
    oracle_sil_corr = pearson_corr(resid[sil_s], noise[sil_s]) if sil_s.sum() > 256 else float("nan")
    oracle_sil_sisdr = si_sdr(resid[sil_s], noise[sil_s]) if sil_s.sum() > 256 else float("nan")

    oracle_all_lsd = log_spectral_distance(mag_R, mag_N)
    oracle_all_psd_corr = psd_corr(mag_R, mag_N)
    oracle_all_env_corr = pearson_corr(frame_energy_db(resid), frame_energy_db(noise))

    # Zero/dead bin fractions (relative to global peak of noisy speech)
    ref_peak = max(float(np.max(mag_Y)), 1e-8)
    dead_thresh = ref_peak * (10.0 ** (-60.0 / 20.0))
    dead_frac_sp = float(np.mean(mag_X[:, vad_f] < dead_thresh)) if vad_f.any() else float("nan")
    dead_frac_sil = float(np.mean(mag_X[:, sil_f] < dead_thresh)) if sil_f.any() else float("nan")

    # Phase preservation vs noisy input Y
    active_X = mag_X > dead_thresh
    cos_diff_XY = np.cos(ph_X - ph_Y)
    ph_pres_sp = (
        float(np.mean(cos_diff_XY[:, vad_f][active_X[:, vad_f]]))
        if vad_f.any() and active_X[:, vad_f].any()
        else float("nan")
    )
    ph_pres_sil = (
        float(np.mean(cos_diff_XY[:, sil_f][active_X[:, sil_f]]))
        if sil_f.any() and active_X[:, sil_f].any()
        else float("nan")
    )

    # Pure quadrature phase leakage on speech-dominant active bins (|S| > 1.5*|N| & |S| > threshold)
    s_dom = (mag_S > 1.5 * mag_N) & (mag_S > 0.02 * ref_peak) & (mag_X > dead_thresh)
    if np.sum(s_dom) > 100:
        # For Y = S + N with |N| << |S|:
        # |S| * sin(angle(Y/S)) ≈ |N| * sin(angle(N/S))
        obs_quad = mag_S[s_dom] * np.sin(ph_X[s_dom] - ph_S[s_dom])
        true_quad = mag_N[s_dom] * np.sin(ph_N[s_dom] - ph_S[s_dom])
        phase_quad_corr = pearson_corr(obs_quad, true_quad)

        # In-phase / magnitude excess leakage: |X| - |S| vs |N| * cos(angle(N/S))
        obs_inph = mag_X[s_dom] - mag_S[s_dom]
        true_inph = mag_N[s_dom] * np.cos(ph_N[s_dom] - ph_S[s_dom])
        mag_inph_corr = pearson_corr(obs_inph, true_inph)

        # Gain-scar correlation: log|X| - log|S| vs log|N| (negative when denoiser attenuates louder-noise bins!)
        log_ratio = np.log(mag_X[s_dom] + 1e-6) - np.log(mag_S[s_dom] + 1e-6)
        log_n = np.log(mag_N[s_dom] + 1e-6)
        gain_scar_corr = pearson_corr(log_ratio, log_n)

        # Also correlation of |log_ratio| with log_n
        abs_distort_corr = pearson_corr(np.abs(log_ratio), log_n)

        # Phase-only sanity: oracle noise estimate strictly from noisy phase!
        # Using real(Y) ≈ |S|cos(ph_S) + |N|cos(ph_N) -> if magnitude set to |S|, resid = |S|(exp(j*ph_X)-exp(j*ph_S))
        phase_only_spec = np.zeros_like(X)
        phase_only_spec[s_dom] = mag_S[s_dom] * (np.exp(1j * ph_X[s_dom]) - np.exp(1j * ph_S[s_dom]))
        # Compare quadrature component power / cosine directly with true N
        true_N_sub = N[s_dom]
        obs_P_sub = phase_only_spec[s_dom]
        ph_complex_corr = float(
            np.real(np.vdot(obs_P_sub, true_N_sub))
            / (np.linalg.norm(obs_P_sub) * np.linalg.norm(true_N_sub) + 1e-12)
        )
    else:
        phase_quad_corr = float("nan")
        mag_inph_corr = float("nan")
        gain_scar_corr = float("nan")
        abs_distort_corr = float("nan")
        ph_complex_corr = float("nan")

    # Local gain proxy: ratio |X|/|Y| in speech bins vs |N|/|S| (negative means heavier attenuation where noise is louder)
    sp_valid = (mag_Y[:, vad_f] > 0.01 * ref_peak) & (mag_S[:, vad_f] > 0.01 * ref_peak) if vad_f.any() else np.zeros((1, 1), bool)
    if vad_f.any() and np.sum(sp_valid) > 100:
        g_est = np.clip(mag_X[:, vad_f][sp_valid] / (mag_Y[:, vad_f][sp_valid] + 1e-8), 0.0, 2.0)
        nsr = np.log(mag_N[:, vad_f][sp_valid] + 1e-6) - np.log(mag_S[:, vad_f][sp_valid] + 1e-6)
        gain_vs_nsr_corr = pearson_corr(g_est, nsr)
    else:
        gain_vs_nsr_corr = float("nan")

    # Gain difference in silence vs speech
    mean_gain_sp = float(np.mean(np.clip(mag_X[:, vad_f] / (mag_Y[:, vad_f] + 1e-8), 0, 2))) if vad_f.any() else float("nan")
    mean_gain_sil = float(np.mean(np.clip(mag_X[:, sil_f] / (mag_Y[:, sil_f] + 1e-8), 0, 2))) if sil_f.any() else float("nan")

    return {
        "speech_sisdr_in": speech_sisdr_in,
        "speech_sisdr_out": speech_sisdr_out,
        "speech_sisdr_delta": speech_sisdr_out - speech_sisdr_in,
        "speech_cov": float(np.mean(vad_f)),
        "proj_gain_db_all": gain_db_all,
        "proj_gain_db_sp": gain_db_sp,
        "proj_gain_db_sil": gain_db_sil,
        "atten_sil_db": atten_sil_db,
        "atten_sp_db": atten_sp_db,
        "mean_gain_sp": mean_gain_sp,
        "mean_gain_sil": mean_gain_sil,
        "dead_frac_sp": dead_frac_sp,
        "dead_frac_sil": dead_frac_sil,
        "direct_corr": direct_corr,
        "direct_sisdr": direct_sisdr,
        "direct_psd_corr": direct_psd_corr,
        "oracle_all_corr": oracle_all_corr,
        "oracle_all_sisdr": oracle_all_sisdr,
        "oracle_sp_corr": oracle_sp_corr,
        "oracle_sp_sisdr": oracle_sp_sisdr,
        "oracle_sil_corr": oracle_sil_corr,
        "oracle_sil_sisdr": oracle_sil_sisdr,
        "oracle_all_lsd": oracle_all_lsd,
        "oracle_all_psd_corr": oracle_all_psd_corr,
        "oracle_all_env_corr": oracle_all_env_corr,
        "ph_pres_sp": ph_pres_sp,
        "ph_pres_sil": ph_pres_sil,
        "phase_quad_corr": phase_quad_corr,
        "ph_complex_corr": ph_complex_corr,
        "mag_inph_corr": mag_inph_corr,
        "gain_scar_corr": gain_scar_corr,
        "abs_distort_corr": abs_distort_corr,
        "gain_vs_nsr_corr": gain_vs_nsr_corr,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    denoisers = get_available_denoisers()
    print(f"Available denoisers ({len(denoisers)}): {list(denoisers.keys())}")

    # Test 1A: Main matrix across all denoisers on held-out TEST split (excluding 'clean' for noise-recovery metrics)
    noise_classes = [c for c in manifest["classes"] if c != "clean"]
    length = 3 * SR
    rng = np.random.default_rng(123)

    mixtures = []
    # 9 noise classes * 2 clips * 3 SNRs = 54 mixtures (fast yet broad coverage!)
    for cls in noise_classes:
        for snr_db in [0.0, 5.0, 10.0]:
            for rep in range(2):
                m = make_mixture(
                    manifest, "test", length=length, snr_db=snr_db,
                    rng=rng, speech_mode="natural", force_class=cls,
                )
                mixtures.append(m)

    print(f"\n[Exp1A] Running {len(mixtures)} mixtures x {len(denoisers)} denoisers ...")
    rows = []
    t0 = time.time()
    for dname, dfn in denoisers.items():
        td = time.time()
        for idx, m in enumerate(mixtures):
            x_hat = dfn(m["noisy"])
            stats = analyze_pair(m["noisy"], m["speech"], m["noise"], x_hat)
            stats.update({
                "denoiser": dname,
                "mix_idx": idx,
                "class": m["meta"]["class"],
                "category": m["meta"]["category"],
                "stationary": m["meta"]["stationary"],
                "snr_db": m["meta"]["snr_db"],
            })
            rows.append(stats)
        print(f"  {dname:20s} done in {time.time() - td:.1f}s")

    df_main = pd.DataFrame(rows)
    df_main.to_csv(OUT_DIR / "exp1_leakage_main.csv", index=False)

    # Print crisp summary table
    cols = [
        "speech_sisdr_delta",
        "proj_gain_db_sp",
        "proj_gain_db_sil",
        "dead_frac_sil",
        "oracle_sp_sisdr",
        "oracle_sil_sisdr",
        "oracle_all_corr",
        "oracle_all_psd_corr",
        "oracle_all_env_corr",
        "ph_pres_sp",
        "phase_quad_corr",
        "mag_inph_corr",
        "gain_scar_corr",
        "gain_vs_nsr_corr",
    ]
    summary = df_main.groupby("denoiser")[cols].mean().round(3)
    print("\n=== Exp1A Summary (mean across 54 test mixtures, SNR 0/5/10 dB) ===")
    print(summary.to_string())

    # Stationary vs non-stationary breakdown
    stat_sum = df_main.groupby(["denoiser", "stationary"])[
        ["proj_gain_db_sp", "proj_gain_db_sil", "oracle_all_corr", "oracle_all_sisdr", "phase_quad_corr"]
    ].mean().round(3)
    print("\n=== Stationary vs Non-Stationary ===")
    print(stat_sum.to_string())

    # Test 1B: Speech-mode ablation (direct proof of user's hypothesis!)
    probe_denoisers = [k for k in ["specsub_soft", "specsub_hard", "noisereduce_stat", "wiener_dd", "nsnet2", "rnnoise", "dns64"] if k in denoisers]
    rng2 = np.random.default_rng(456)
    modes = ["silence", "sparse", "natural", "continuous", "half_split"]
    rows_mode = []
    # 12 clips per mode (mix of stationary & non-stationary)
    mode_classes = ["synthetic_stat", "env_broadband", "urban_motor", "alarm_tonal", "transient_impulse", "babble"]
    print(f"\n[Exp1B] Speech-mode probe: {modes} x {len(probe_denoisers)} denoisers ...")
    for mode in modes:
        mode_mix = [
            make_mixture(manifest, "test", length=length, snr_db=5.0, rng=rng2, speech_mode=mode, force_class=cls)
            for cls in mode_classes
            for _ in range(2)
        ]
        for dname in probe_denoisers:
            dfn = denoisers[dname]
            for idx, m in enumerate(mode_mix):
                x_hat = dfn(m["noisy"])
                stats = analyze_pair(m["noisy"], m["speech"], m["noise"], x_hat)
                stats.update({
                    "denoiser": dname,
                    "mode": mode,
                    "class": m["meta"]["class"],
                    "stationary": m["meta"]["stationary"],
                })
                rows_mode.append(stats)

    df_mode = pd.DataFrame(rows_mode)
    df_mode.to_csv(OUT_DIR / "exp1_speech_mode.csv", index=False)
    m_sum = df_mode.groupby(["denoiser", "mode"])[
        ["speech_cov", "proj_gain_db_all", "oracle_all_corr", "oracle_all_sisdr", "oracle_all_psd_corr", "oracle_all_env_corr"]
    ].mean().round(3)
    print("\n=== Exp1B Speech-Mode Summary (SNR=5 dB) ===")
    print(m_sum.to_string())

    # Test 1C: Phase-destroy & Floor-sweep physics check on spectral subtraction
    print("\n[Exp1C] Physics sweep: spectral subtraction floor & phase mode ...")
    rows_fl = []
    fl_mix = [
        make_mixture(manifest, "test", length=length, snr_db=5.0, rng=np.random.default_rng(789 + i), speech_mode="natural", force_class=cls)
        for i, cls in enumerate(mode_classes * 2)
    ]
    for floor_db, beta in [(-6, 0.5), (-12, 0.25), (-20, 0.1), (-26, 0.05), (-40, 0.01), (-60, 0.001), (-120, 0.0)]:
        for ph_mode in ["keep", "random"]:
            for idx, m in enumerate(fl_mix):
                from .denoisers import spectral_subtraction
                x_hat = spectral_subtraction(
                    m["noisy"], SR, alpha=1.8, beta=beta, smooth_gain=(beta > 0), phase_mode=ph_mode, rng_seed=idx
                )
                stats = analyze_pair(m["noisy"], m["speech"], m["noise"], x_hat)
                stats.update({"floor_db": floor_db, "beta": beta, "phase_mode": ph_mode, "class": m["meta"]["class"]})
                rows_fl.append(stats)

    df_fl = pd.DataFrame(rows_fl)
    df_fl.to_csv(OUT_DIR / "exp1_floor_phase_probe.csv", index=False)
    print("\n=== Exp1C Floor x Phase Summary (SNR=5 dB) ===")
    print(
        df_fl.groupby(["phase_mode", "floor_db"])[
            ["proj_gain_db_sp", "proj_gain_db_sil", "oracle_all_corr", "oracle_all_sisdr", "phase_quad_corr", "mag_inph_corr", "gain_scar_corr"]
        ].mean().round(3).to_string()
    )

    with open(OUT_DIR / "exp1_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": round(time.time() - t0, 1),
                "denoisers": list(denoisers.keys()),
                "main_summary": summary.to_dict(),
            },
            f,
            indent=2,
        )
    print(f"\n[Exp1 complete in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
