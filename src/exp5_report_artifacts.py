"""Generate publication-quality matplotlib plots and listenable .wav comparison bundles."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from .audio_utils import SR, stft_np
from .train_eval import CACHE_DIR, LOG_FLOOR

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
PLOTS_DIR = ROOT / "results" / "plots"
SAMPLES_DIR = ROOT / "results" / "samples"
PREDS_DIR = ROOT / "results" / "preds"

plt.rcParams.update({
    "figure.dpi": 140,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
})


def _save_wav(path: Path, x: np.ndarray, peak_norm: float = 0.85) -> None:
    x = np.asarray(x, dtype=np.float32)
    pk = float(np.max(np.abs(x)))
    if pk > 1e-6:
        x = x * (peak_norm / pk)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, SR)


def plot_fig1_leakage() -> None:
    p = METRICS_DIR / "exp1_leakage_main.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    cols = [
        ("proj_gain_db_sp", "Resid Gain\nSpeech (dB)"),
        ("proj_gain_db_sil", "Resid Gain\nSilence (dB)"),
        ("oracle_sp_sisdr", "Oracle SI-SDR\nSpeech (dB)"),
        ("oracle_sil_sisdr", "Oracle SI-SDR\nSilence (dB)"),
        ("ph_pres_sp", "Phase Pres.\ncos(∠X−∠Y)"),
        ("phase_quad_corr", "Phase Quad.\nLeakage r"),
        ("mag_inph_corr", "Mag In-Phase\nLeakage r"),
        ("gain_scar_corr", "Gain-Scar\nCorr r"),
    ]
    g = df.groupby("denoiser")[[c[0] for c in cols]].mean()
    # Order denoisers sensibly from classical to neural
    order = [d for d in ["specsub_soft", "specsub_hard", "noisereduce_stat", "noisereduce_nonstat", "wiener_dd", "mmse_lsa", "nsnet2", "rnnoise", "deepfilternet", "dns64"] if d in g.index]
    order += [d for d in g.index if d not in order]
    g = g.loc[order]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.2, 0.52 * len(g) + 1.5)), gridspec_kw={"width_ratios": [1.0, 1.1]})
    # Left: dB metrics
    db_cols = cols[:4]
    vals_db = g[[c[0] for c in db_cols]].values
    im0 = axes[0].imshow(vals_db, cmap="RdYlGn", aspect="auto", vmin=-45, vmax=10)
    axes[0].set_xticks(range(len(db_cols)))
    axes[0].set_xticklabels([c[1] for c in db_cols])
    axes[0].set_yticks(range(len(g)))
    axes[0].set_yticklabels(g.index)
    axes[0].set_title("Physical Residual Noise Survival (dB)")
    for i in range(vals_db.shape[0]):
        for j in range(vals_db.shape[1]):
            v = vals_db[i, j]
            txt = f"{v:.1f}" if np.isfinite(v) else "nan"
            axes[0].text(j, i, txt, ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    # Right: correlation metrics
    r_cols = cols[4:]
    vals_r = g[[c[0] for c in r_cols]].values
    im1 = axes[1].imshow(vals_r, cmap="coolwarm", aspect="auto", vmin=-0.8, vmax=1.0)
    axes[1].set_xticks(range(len(r_cols)))
    axes[1].set_xticklabels([c[1] for c in r_cols])
    axes[1].set_yticks(range(len(g)))
    axes[1].set_yticklabels([""] * len(g))
    axes[1].set_title("Phase, Magnitude & Gain-Scar Leakage (Correlation)")
    for i in range(vals_r.shape[0]):
        for j in range(vals_r.shape[1]):
            v = vals_r[i, j]
            txt = f"{v:.2f}" if np.isfinite(v) else "nan"
            axes[1].text(j, i, txt, ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    fig.suptitle("Phase 1 — Information-Theoretic Leakage Matrix Across Denoisers (SNR 0/5/10 dB)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig1_leakage_heatmap.png")
    plt.close()


def plot_fig2_speech_mode() -> None:
    p1 = METRICS_DIR / "exp1_speech_mode.csv"
    p3 = METRICS_DIR / "exp3_speech_mode.csv"
    if not p1.exists() and not p3.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    modes = ["silence", "sparse", "natural", "continuous", "half_split"]
    x = np.arange(len(modes))

    if p1.exists():
        df1 = pd.read_csv(p1)
        for d in df1["denoiser"].unique():
            sub = df1[df1["denoiser"] == d].groupby("mode")["oracle_all_corr"].mean().reindex(modes)
            axes[0].plot(x, sub.values, marker="o", label=d)
        axes[0].set_xticks(x); axes[0].set_xticklabels(modes, rotation=20)
        axes[0].set_ylabel("Oracle Residual Waveform Corr (r)")
        axes[0].set_title("Physics Upper Bound vs Speech Mode")
        axes[0].legend(fontsize=7, loc="best")
        axes[0].grid(alpha=0.3)

    if p3.exists():
        df3 = pd.read_csv(p3).set_index("mode").reindex(modes)
        axes[1].plot(x, df3["wav_corr"].values, marker="o", label="All frames")
        axes[1].plot(x, df3["wav_corr_sp"].values, marker="s", label="Active speech frames")
        axes[1].plot(x, df3["wav_corr_sil"].values, marker="^", label="Silence frames")
        axes[1].set_xticks(x); axes[1].set_xticklabels(modes, rotation=20)
        axes[1].set_ylabel("UNet Waveform Corr (r)")
        axes[1].set_title("Recovered Waveform Corr (specsub_soft)")
        axes[1].legend(fontsize=7.5)
        axes[1].grid(alpha=0.3)

        axes[2].plot(x, df3["lsd_db"].values, marker="o", label="LSD (dB, ↓ better)")
        ax2b = axes[2].twinx()
        ax2b.plot(x, df3["cls_acc"].values, marker="s", color="tab:green", label="CLS Acc (↑ better)")
        axes[2].set_xticks(x); axes[2].set_xticklabels(modes, rotation=20)
        axes[2].set_ylabel("LSD (dB)", color="tab:blue")
        ax2b.set_ylabel("10-Class Accuracy", color="tab:green")
        axes[2].set_title("Spectral Error & Noise-Type Acc vs Speech Mode")
        axes[2].grid(alpha=0.3)

    fig.suptitle("Effect of Speech Coverage / Overlap on Noise Recovery", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig2_speech_mode_physics.png")
    plt.close()


def plot_fig3_floor_phase() -> None:
    p1 = METRICS_DIR / "exp1_floor_phase_probe.csv"
    p3 = METRICS_DIR / "exp3_floor_phase_sweep.csv"
    if not p3.exists() and not p1.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    if p1.exists():
        df1 = pd.read_csv(p1)
        for ph, sty in [("keep", "-o"), ("random", "--s")]:
            sub = df1[df1["phase_mode"] == ph].groupby("floor_db")["oracle_all_corr"].mean().sort_index()
            axes[0].plot(sub.index, sub.values, sty, label=f"phase={ph}")
        axes[0].set_xlabel("Spectral Floor β (dB, -120 = hard zero)")
        axes[0].set_ylabel("Oracle Residual Waveform Corr (r)")
        axes[0].set_title("Physics Upper Bound vs Floor & Phase")
        axes[0].legend(); axes[0].grid(alpha=0.3)

    if p3.exists():
        df3 = pd.read_csv(p3)
        for ph, sty in [("keep", "-o"), ("random", "--s")]:
            sub = df3[df3["phase_mode"] == ph].sort_values("floor_db")
            axes[1].plot(sub["floor_db"], sub["wav_corr"], sty, label=f"full UNet (ph={ph})")
            axes[2].plot(sub["floor_db"], sub["lsd_db"], sty, label=f"LSD (ph={ph})")
        sub_k = df3[df3["phase_mode"] == "keep"].sort_values("floor_db")
        if "mag_only_wav_corr" in sub_k.columns and sub_k["mag_only_wav_corr"].notna().any():
            axes[1].plot(sub_k["floor_db"], sub_k["mag_only_wav_corr"], ":^", label="mag_only UNet")
            axes[2].plot(sub_k["floor_db"], sub_k["mag_only_lsd"], ":^", label="LSD mag_only")
        axes[1].set_xlabel("Spectral Floor β (dB)")
        axes[1].set_ylabel("UNet Waveform Corr (r)")
        axes[1].set_title("ML Waveform Recovery vs Floor & Phase")
        axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.3)

        axes[2].set_xlabel("Spectral Floor β (dB)")
        axes[2].set_ylabel("LSD (dB, ↓ better)")
        axes[2].set_title("ML Spectrogram Error vs Floor & Phase")
        axes[2].legend(fontsize=7.5); axes[2].grid(alpha=0.3)

    fig.suptitle("Suppression Floor Transition & Causal Phase-Leakage Test (SNR=5 dB)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig3_floor_phase_transition.png")
    plt.close()


def plot_fig4_exp2_ablations() -> None:
    p = METRICS_DIR / "exp2_results_specsub_soft.json"
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        res = json.load(f)
    tags = [r["tag"] for r in res]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    # 1. Classification acc & Binary AUROC
    accs = [r["classifier"]["accuracy"] for r in res]
    aurocs = [r["classifier"]["binary_noise_auroc"] for r in res]
    x = np.arange(len(tags))
    w = 0.38
    axes[0].bar(x - w / 2, accs, w, label="10-class Acc")
    axes[0].bar(x + w / 2, aurocs, w, label="Binary AUROC")
    axes[0].axhline(0.1, color="red", linestyle="--", linewidth=1, label="Chance (0.1)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05); axes[0].set_title("Noise Classification & Detection")
    axes[0].legend(fontsize=7.5); axes[0].grid(axis="y", alpha=0.3)

    # 2. Waveform corr & SI-SDR (only rows with UNet)
    ures = [r for r in res if "unet" in r]
    utags = [r["tag"] for r in ures]
    ux = np.arange(len(utags))
    axes[1].bar(ux - w / 2, [r["unet"]["wav_corr"] for r in ures], w, label="wav_corr (all)")
    axes[1].bar(ux + w / 2, [r["unet"]["wav_corr_sp"] for r in ures], w, label="wav_corr (speech)")
    axes[1].set_xticks(ux); axes[1].set_xticklabels(utags, rotation=30, ha="right", fontsize=8)
    axes[1].set_title("Waveform Recovery Corr (r)")
    axes[1].legend(fontsize=7.5); axes[1].grid(axis="y", alpha=0.3)

    # 3. Spectrogram metrics (PSD corr, Env corr, 2D logmag corr)
    w3 = 0.25
    axes[2].bar(ux - w3, [r["unet"]["psd_corr"] for r in ures], w3, label="PSD shape r")
    axes[2].bar(ux, [r["unet"]["env_corr"] for r in ures], w3, label="Envelope r")
    axes[2].bar(ux + w3, [r["unet"]["logmag_corr_2d"] for r in ures], w3, label="2D log-mag r")
    axes[2].set_xticks(ux); axes[2].set_xticklabels(utags, rotation=30, ha="right", fontsize=8)
    axes[2].set_title("Spectrogram / Envelope / PSD Correlations")
    axes[2].legend(fontsize=7.5); axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("Phase 2 — Single-Denoiser Ablations & Sanity Controls (specsub_soft)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_exp2_ablations.png")
    plt.close()


def plot_fig5_snr_and_classes() -> None:
    ps = METRICS_DIR / "exp3_snr_sweep.csv"
    pc = METRICS_DIR / "exp3_by_class_specsub_soft.csv"
    if not ps.exists() and not pc.exists():
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    if ps.exists():
        ds = pd.read_csv(ps).sort_values("snr_db")
        axes[0].plot(ds["snr_db"], ds["wav_corr"], "-o", label="wav_corr (r)")
        axes[0].plot(ds["snr_db"], ds["env_corr"], "-s", label="env_corr (r)")
        axes[0].plot(ds["snr_db"], ds["psd_corr"], "-^", label="psd_corr (r)")
        axes[0].plot(ds["snr_db"], ds["cls_acc"], "--d", label="CLS acc")
        axes[0].set_xlabel("Input SNR (dB, higher = quieter noise)")
        axes[0].set_ylabel("Score / Correlation")
        axes[0].set_title("Recovery Quality vs Input SNR (specsub_soft)")
        axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    if pc.exists():
        dc = pd.read_csv(pc).set_index("class").sort_values("wav_corr", ascending=True)
        y = np.arange(len(dc))
        h = 0.27
        axes[1].barh(y - h, dc["wav_corr"], h, label="wav_corr")
        axes[1].barh(y, dc["env_corr"], h, label="env_corr")
        axes[1].barh(y + h, dc["psd_corr"], h, label="psd_corr")
        axes[1].set_yticks(y); axes[1].set_yticklabels(dc.index, fontsize=8)
        axes[1].set_xlabel("Correlation (r)")
        axes[1].set_title("Per-Noise-Class Recovery (specsub_soft)")
        axes[1].legend(fontsize=7.5); axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Phase 3 — SNR Dependence & Noise-Type Breakdown", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig5_snr_and_classes.png")
    plt.close()


def plot_fig6_transfer_matrices() -> None:
    p = METRICS_DIR / "exp4_transfer_matrix.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    metrics = [
        ("wav_corr", "Waveform Corr (r)", "viridis", 0.0, None),
        ("env_corr", "Envelope Corr (r)", "viridis", 0.0, 1.0),
        ("lsd_db", "LSD (dB, ↓ better)", "magma_r", None, None),
        ("cls_acc", "10-Class Acc", "viridis", 0.0, 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.8))
    for ax, (m, title, cmap, vmin, vmax) in zip(axes.ravel(), metrics):
        piv = df.pivot(index="train_denoiser", columns="test_denoiser", values=m)
        vals = piv.values
        im = ax.imshow(vals, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=8)
        ax.set_xlabel("Test Denoiser")
        ax.set_ylabel("Train Denoiser")
        ax.set_title(title)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                mid = (np.nanmax(vals) + np.nanmin(vals)) / 2
                txt_color = "white" if ((m == "lsd_db" and v > mid) or (m != "lsd_db" and v < mid)) else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=txt_color)
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle("Phase 4 — Cross-Denoiser N × N Transfer Matrix (Train Row → Test Column)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig6_cross_denoiser_matrices.png")
    plt.close()


def plot_fig7_lodo_and_id() -> None:
    pl = METRICS_DIR / "exp4_lodo.csv"
    pg = METRICS_DIR / "exp4_generalist.csv"
    px = METRICS_DIR / "exp4_transfer_matrix.csv"
    pi = METRICS_DIR / "exp4_denoiser_id.json"
    if not pl.exists():
        return
    dl = pd.read_csv(pl)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    x = np.arange(len(dl))
    w = 0.27
    gen_wav = gen_cls = None
    if pg.exists():
        dg = pd.read_csv(pg).set_index("test_denoiser")
        gen_wav = [dg.loc[d, "wav_corr"] if d in dg.index else np.nan for d in dl["held_out"]]
        gen_cls = [dg.loc[d, "cls_acc"] if d in dg.index else np.nan for d in dl["held_out"]]

    axes[0].bar(x - w, dl["spec_wav_r"], w, label="Specialist (same)")
    if gen_wav is not None:
        axes[0].bar(x, gen_wav, w, label="Generalist (seen)")
    axes[0].bar(x + w, dl["lodo_wav_r"], w, label="LODO (UNSEEN)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(dl["held_out"], rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Waveform Corr (r)")
    axes[0].set_title("Unseen Denoiser Waveform Recovery")
    axes[0].legend(fontsize=7.5); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, dl["spec_cls_acc"], w, label="Specialist (same)")
    if gen_cls is not None:
        axes[1].bar(x, gen_cls, w, label="Generalist (seen)")
    axes[1].bar(x + w, dl["lodo_cls_acc"], w, label="LODO (UNSEEN)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(dl["held_out"], rotation=25, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.0); axes[1].set_ylabel("10-Class Accuracy")
    axes[1].set_title("Unseen Denoiser Classification")
    axes[1].legend(fontsize=7.5); axes[1].grid(axis="y", alpha=0.3)

    if pi.exists():
        with open(pi, "r", encoding="utf-8") as f:
            di = json.load(f)
        cm = np.array(di["confusion_matrix"], dtype=np.float64)
        cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = axes[2].imshow(cm_n, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axes[2].set_xticks(range(len(di["denoisers"])))
        axes[2].set_xticklabels(di["denoisers"], rotation=30, ha="right", fontsize=7.5)
        axes[2].set_yticks(range(len(di["denoisers"])))
        axes[2].set_yticklabels(di["denoisers"], fontsize=7.5)
        axes[2].set_title(f"Denoiser-ID Router (Acc={di['accuracy']:.1%})")
        for i in range(cm_n.shape[0]):
            for j in range(cm_n.shape[1]):
                axes[2].text(j, i, f"{cm_n[i, j]:.2f}", ha="center", va="center", fontsize=7,
                             color="white" if cm_n[i, j] > 0.5 else "black")
        fig.colorbar(im, ax=axes[2], shrink=0.8)

    fig.suptitle("Phase 4 — Generalist vs LODO (Unseen Denoiser) & Denoiser-ID Router", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig7_lodo_and_id.png")
    plt.close()


def export_examples_and_spectrograms() -> None:
    """Export listenable .wav bundles + side-by-side spectrogram figure."""
    d_show = "specsub_soft"
    lm_p = PREDS_DIR / f"exp4_diag_{d_show}_logmag.npy"
    wav_p = PREDS_DIR / f"exp4_diag_{d_show}_wav.npy"
    if not lm_p.exists():
        lm_p = PREDS_DIR / "exp2_full_logmag.npy"
        wav_p = PREDS_DIR / "exp2_full_wav.npy"
    if not lm_p.exists():
        return

    te_dir = CACHE_DIR / "test"
    noisy = np.load(te_dir / "noisy.npy")
    speech = np.load(te_dir / "speech.npy")
    noise = np.load(te_dir / "noise.npy")
    denoised = np.load(te_dir / f"denoised_{d_show}.npy")
    with open(te_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    pred_lm = np.load(lm_p).astype(np.float32)
    pred_wav = np.load(wav_p).astype(np.float32)

    # Pick representative cases: fan/pink (stationary), siren (alarm_tonal), keyboard/impulse, babble
    picks = []
    for target_cls in ["synthetic_stat", "alarm_tonal", "transient_impulse", "babble"]:
        cands = [i for i, m in enumerate(meta) if m["class"] == target_cls and 0.0 <= m["snr_db"] <= 8.0]
        if cands:
            picks.append((target_cls, cands[0]))

    if not picks:
        return

    # Save wav bundles for each picked denoiser that has saved diagonal preds
    diag_files = sorted(PREDS_DIR.glob("exp4_diag_*_wav.npy"))
    sample_denoisers = [p.stem.replace("exp4_diag_", "").replace("_wav", "") for p in diag_files] or [d_show]
    for dname in sample_denoisers:
        wp = PREDS_DIR / f"exp4_diag_{dname}_wav.npy"
        if not wp.exists():
            wp = wav_p
        pw = np.load(wp)
        den = np.load(te_dir / f"denoised_{dname}.npy")
        for cls, idx in picks[:3]:
            cdir = SAMPLES_DIR / f"{dname}__{cls}_snr{int(round(meta[idx]['snr_db']))}"
            _save_wav(cdir / "1_speech_clean.wav", speech[idx])
            _save_wav(cdir / "2_noise_true.wav", noise[idx])
            _save_wav(cdir / "3_noisy_mix.wav", noisy[idx])
            _save_wav(cdir / "4_denoised_input.wav", den[idx])
            _save_wav(cdir / "5_noise_recovered.wav", pw[idx])

    # Build side-by-side spectrogram figure for specsub_soft
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 2.7 * len(picks)))
    if len(picks) == 1:
        axes = axes[None, :]
    titles = ["Noisy Mix", f"Denoised ({d_show})", "True Noise", "Recovered Noise (log-mag head)", "Recovered Noise (wav iSTFT)"]
    for ri, (cls, idx) in enumerate(picks):
        specs = [
            20 * np.log10(np.abs(stft_np(noisy[idx]))[:256] + 1e-4),
            20 * np.log10(np.abs(stft_np(denoised[idx]))[:256] + 1e-4),
            20 * np.log10(np.abs(stft_np(noise[idx]))[:256] + 1e-4),
            20 * (pred_lm[idx] / np.log(10.0)),
            20 * np.log10(np.abs(stft_np(pred_wav[idx]))[:256] + 1e-4),
        ]
        for ci, sp_db in enumerate(specs):
            im = axes[ri, ci].imshow(sp_db, origin="lower", aspect="auto", cmap="magma", vmin=-65, vmax=5)
            if ri == 0:
                axes[ri, ci].set_title(titles[ci], fontsize=9)
            if ci == 0:
                axes[ri, ci].set_ylabel(f"{cls}\n({meta[idx]['category']},\nSNR {meta[idx]['snr_db']:.1f} dB)", fontsize=7.5)
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])

    fig.suptitle(f"Spectrogram Comparison: True vs Recovered Noise ({d_show}, Held-Out Test Set)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig8_spectrogram_examples.png")
    plt.close()


def plot_fig9_codec_and_neural_mode() -> None:
    pc = METRICS_DIR / "exp3b_codec_survival.csv"
    pd_df = METRICS_DIR / "exp3b_df3_atten_lim.csv"
    pn = METRICS_DIR / "exp3b_neural_speech_mode.csv"
    if not pc.exists() and not pn.exists():
        return
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    if pc.exists():
        dc = pd.read_csv(pc)
        codecs = ["float32", "int16", "mp3_128k", "mp3_64k", "opus_32k", "opus_16k"]
        xc = np.arange(len(codecs))
        for d in dc["denoiser"].unique():
            sub = dc[dc["denoiser"] == d].set_index("codec").reindex(codecs)
            axes[0].plot(xc, sub["wav_corr"].values, marker="o", label=d)
        axes[0].set_xticks(xc); axes[0].set_xticklabels(codecs, rotation=25, ha="right", fontsize=8)
        axes[0].set_ylabel("UNet Waveform Corr (r)")
        axes[0].set_title("Codec & Quantization Survival (Waveform)")
        axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.3)

    if pd_df.exists():
        dd = pd.read_csv(pd_df).sort_values("atten_lim_db")
        axes[1].plot(dd["atten_lim_db"], dd["wav_corr"], "-o", label="wav_corr (r)")
        axes[1].plot(dd["atten_lim_db"], dd["env_corr"], "-s", label="env_corr (r)")
        axes[1].plot(dd["atten_lim_db"], dd["cls_acc"], "--^", label="CLS acc")
        axes[1].set_xlabel("DeepFilterNet3 Attenuation Limit (dB)")
        axes[1].set_ylabel("Score / Correlation")
        axes[1].set_title("DF3 Attenuation-Limit Knob Sweep")
        axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.3)

    if pn.exists():
        dn = pd.read_csv(pn)
        modes = ["silence", "sparse", "natural", "continuous", "half_split"]
        xm = np.arange(len(modes))
        for d in dn["denoiser"].unique():
            sub = dn[dn["denoiser"] == d].set_index("mode").reindex(modes)
            axes[2].plot(xm, sub["wav_corr"].values, marker="o", label=f"{d} wav_r")
            axes[2].plot(xm, sub["cls_acc"].values, marker="x", linestyle="--", label=f"{d} cls")
        axes[2].set_xticks(xm); axes[2].set_xticklabels(modes, rotation=20, fontsize=8)
        axes[2].set_ylabel("Score / Correlation")
        axes[2].set_title("Neural Denoisers vs Speech Mode (ML)")
        axes[2].legend(fontsize=6.5, ncol=2); axes[2].grid(alpha=0.3)

    fig.suptitle("Phase 3B — Real-World Codec Survival, DF3 Limit & Neural Speech-Mode Sweep", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig9_codec_and_neural_mode.png")
    plt.close()


def plot_fig8b_neural_spectrograms() -> None:
    """Compare true vs recovered noise spectrograms across classical & neural denoisers."""
    te_dir = CACHE_DIR / "test"
    with open(te_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Pick a clear stationary/alarm clip around SNR 0..5 dB
    cands = [i for i, m in enumerate(meta) if m["class"] == "alarm_tonal" and -2.0 <= m["snr_db"] <= 6.0]
    if not cands:
        return
    idx = cands[0]
    noise = np.load(te_dir / "noise.npy")[idx]
    noisy = np.load(te_dir / "noisy.npy")[idx]
    show_d = [d for d in ["noisereduce_stat", "specsub_hard", "deepfilternet", "rnnoise", "dns64"] if (PREDS_DIR / f"exp4_diag_{d}_wav.npy").exists()]
    if not show_d:
        return

    fig, axes = plt.subplots(len(show_d), 4, figsize=(13.2, 2.35 * len(show_d)))
    if len(show_d) == 1:
        axes = axes[None, :]
    cols = ["Noisy Mix", "Denoised Input", "True Noise", "Recovered Noise (iSTFT)"]
    for ri, d in enumerate(show_d):
        den = np.load(te_dir / f"denoised_{d}.npy")[idx]
        rec = np.load(PREDS_DIR / f"exp4_diag_{d}_wav.npy")[idx]
        specs = [
            20 * np.log10(np.abs(stft_np(noisy))[:256] + 1e-4),
            20 * np.log10(np.abs(stft_np(den))[:256] + 1e-4),
            20 * np.log10(np.abs(stft_np(noise))[:256] + 1e-4),
            20 * np.log10(np.abs(stft_np(rec))[:256] + 1e-4),
        ]
        for ci, sp_db in enumerate(specs):
            axes[ri, ci].imshow(sp_db, origin="lower", aspect="auto", cmap="magma", vmin=-65, vmax=5)
            if ri == 0:
                axes[ri, ci].set_title(cols[ci], fontsize=9)
            if ci == 0:
                axes[ri, ci].set_ylabel(d, fontsize=8.5, fontweight="bold")
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])
    fig.suptitle(f"Across Denoisers: True vs Recovered Noise ({meta[idx]['category']}, SNR {meta[idx]['snr_db']:.1f} dB)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig8b_spectrogram_neural.png")
    plt.close()


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_leakage()
    plot_fig2_speech_mode()
    plot_fig3_floor_phase()
    plot_fig4_exp2_ablations()
    plot_fig5_snr_and_classes()
    plot_fig6_transfer_matrices()
    plot_fig7_lodo_and_id()
    plot_fig9_codec_and_neural_mode()
    export_examples_and_spectrograms()
    plot_fig8b_neural_spectrograms()
    print(f"[Exp5] Plots saved to {PLOTS_DIR}: {sorted(p.name for p in PLOTS_DIR.glob('*.png'))}")
    print(f"[Exp5] Sample bundles saved to {SAMPLES_DIR}: {len(list(SAMPLES_DIR.iterdir()))} cases")


if __name__ == "__main__":
    main()
