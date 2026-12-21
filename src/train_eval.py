"""Reusable training & evaluation helpers for NoiseRecoverUNet and NoiseClassifierCNN."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .audio_utils import (
    SR,
    frame_energy_db,
    frame_vad,
    log_spectral_distance,
    pearson_corr,
    psd_corr,
    psd_rmse_db,
    si_sdr,
    stft_np,
)
from .models import (
    NoiseClassifierCNN,
    NoiseRecoverUNet,
    compute_stft_features,
    input_channels_for_mode,
    reconstruct_wav_from_cplx,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "bench_v1"
CPLX_SCALE = 1.0
LOG_FLOOR = 1e-4


def _raw_cplx_if_full(spec_full: torch.Tensor, input_mode: str) -> torch.Tensor | None:
    if input_mode != "full":
        return None
    s = spec_full[:, :256, :] / CPLX_SCALE
    return torch.stack([s.real, s.imag], dim=1)


def load_split_arrays(split: str, denoiser_key: str) -> dict[str, Any]:
    """Load cached float32 waveforms & metadata for one (split, denoiser)."""
    d = CACHE_DIR / split
    noisy = np.load(d / "noisy.npy")
    speech = np.load(d / "speech.npy")
    noise = np.load(d / "noise.npy")
    if denoiser_key == "raw_noisy":
        inp = noisy
    elif denoiser_key == "clean_speech":
        inp = speech
    else:
        inp = np.load(d / f"denoised_{denoiser_key}.npy")
    with open(d / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {"input": inp, "noisy": noisy, "speech": speech, "noise": noise, "meta": meta}


def _target_stft(noise_wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log_mag_256, cplx_256_scaled) for ground-truth noise waveform."""
    win = torch.hann_window(512, device=noise_wav.device, dtype=noise_wav.dtype)
    spec = torch.stft(
        noise_wav,
        n_fft=512,
        hop_length=128,
        win_length=512,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )[:, :256, :]
    mag = spec.abs()
    log_mag = torch.log(mag + LOG_FLOOR)
    cplx = torch.stack([spec.real, spec.imag], dim=1) / CPLX_SCALE
    return log_mag, cplx


def _frame_mask_to_samples(mask: np.ndarray, n_samples: int, hop: int = 128) -> np.ndarray:
    idx = np.clip(np.arange(n_samples) // hop, 0, len(mask) - 1)
    return mask[idx]


def compute_mean_train_mag_baseline(noise_wavs: np.ndarray, metas: list[dict]) -> np.ndarray:
    """Average magnitude spectrogram across non-clean train noises (sanity floor baseline)."""
    mags = []
    for i, m in enumerate(metas):
        if m["class"] != "clean":
            mags.append(np.abs(stft_np(noise_wavs[i]))[:256, :])
    return np.mean(np.stack(mags, axis=0), axis=0).astype(np.float32)


def train_recover_unet(
    train_inp: np.ndarray,
    train_noise: np.ndarray,
    val_inp: np.ndarray,
    val_noise: np.ndarray,
    input_mode: str = "full",
    epochs: int = 16,
    batch_size: int = 24,
    lr: float = 3e-3,
    base_ch: int = 24,
    crop_len: int = 16000,
    seed: int = 42,
    save_path: Path | None = None,
    verbose: bool = True,
    train_noise_perm: bool = False,
) -> tuple[NoiseRecoverUNet, list[dict[str, float]]]:
    """Train NoiseRecoverUNet on CPU (random 1.0s crops for speed + shift augmentation) and keep best val."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if train_noise_perm:
        rng = np.random.default_rng(seed + 999)
        train_noise = train_noise[rng.permutation(len(train_noise))]

    in_ch = input_channels_for_mode(input_mode)
    model = NoiseRecoverUNet(in_ch=in_ch, base_ch=base_ch, dropout=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_ds = TensorDataset(torch.from_numpy(train_inp), torch.from_numpy(train_noise))
    va_ds = TensorDataset(torch.from_numpy(val_inp), torch.from_numpy(val_noise))
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    best_val = float("inf")
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for x, n in tr_dl:
            if crop_len > 0 and x.shape[1] > crop_len:
                st = int(torch.randint(0, x.shape[1] - crop_len + 1, (1,)).item())
                x = x[:, st : st + crop_len]
                n = n[:, st : st + crop_len]
            feats, spec_x = compute_stft_features(x, input_mode=input_mode, log_floor=LOG_FLOOR)
            raw_cx = _raw_cplx_if_full(spec_x, input_mode)
            tgt_logmag, tgt_cplx = _target_stft(n)

            opt.zero_grad(set_to_none=True)
            pred_logmag, pred_cplx = model(feats, raw_cplx_256=raw_cx)

            l_mag = F.l1_loss(pred_logmag, tgt_logmag)
            p_psd = torch.log(torch.mean(torch.exp(pred_logmag.clamp(-10, 4)) ** 2, dim=-1) + 1e-8)
            t_psd = torch.log(torch.mean(torch.exp(tgt_logmag) ** 2, dim=-1) + 1e-8)
            l_psd = F.l1_loss(p_psd, t_psd)
            p_env = torch.log(torch.mean(torch.exp(pred_logmag.clamp(-10, 4)) ** 2, dim=-2) + 1e-8)
            t_env = torch.log(torch.mean(torch.exp(tgt_logmag) ** 2, dim=-2) + 1e-8)
            l_env = F.l1_loss(p_env, t_env)
            l_cplx = F.l1_loss(pred_cplx, tgt_cplx) * 2.5 + 0.5 * F.mse_loss(pred_cplx, tgt_cplx)

            loss = l_mag + 0.3 * l_psd + 0.3 * l_env + l_cplx
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            bs = x.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            n_tr += bs
        sched.step()

        model.eval()
        va_loss_sum = 0.0
        va_mag_sum = 0.0
        n_va = 0
        with torch.no_grad():
            for x, n in va_dl:
                feats, spec_x = compute_stft_features(x, input_mode=input_mode, log_floor=LOG_FLOOR)
                raw_cx = _raw_cplx_if_full(spec_x, input_mode)
                tgt_logmag, tgt_cplx = _target_stft(n)
                pred_logmag, pred_cplx = model(feats, raw_cplx_256=raw_cx)
                l_mag = F.l1_loss(pred_logmag, tgt_logmag)
                p_psd = torch.log(torch.mean(torch.exp(pred_logmag.clamp(-10, 4)) ** 2, dim=-1) + 1e-8)
                t_psd = torch.log(torch.mean(torch.exp(tgt_logmag) ** 2, dim=-1) + 1e-8)
                p_env = torch.log(torch.mean(torch.exp(pred_logmag.clamp(-10, 4)) ** 2, dim=-2) + 1e-8)
                t_env = torch.log(torch.mean(torch.exp(tgt_logmag) ** 2, dim=-2) + 1e-8)
                l_cplx = F.l1_loss(pred_cplx, tgt_cplx) * 2.5 + 0.5 * F.mse_loss(pred_cplx, tgt_cplx)
                loss = l_mag + 0.3 * F.l1_loss(p_psd, t_psd) + 0.3 * F.l1_loss(p_env, t_env) + l_cplx
                bs = x.shape[0]
                va_loss_sum += float(loss.item()) * bs
                va_mag_sum += float(l_mag.item()) * bs
                n_va += bs

        tr_l = tr_loss_sum / max(n_tr, 1)
        va_l = va_loss_sum / max(n_va, 1)
        va_m = va_mag_sum / max(n_va, 1)
        history.append({"epoch": ep, "train_loss": tr_l, "val_loss": va_l, "val_mag_l1": va_m, "sec": time.time() - t0})
        if va_l < best_val:
            best_val = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"    ep {ep:2d}/{epochs}: tr={tr_l:.4f} va={va_l:.4f} mag={va_m:.4f} ({time.time() - t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "input_mode": input_mode, "base_ch": base_ch}, save_path)
    return model, history


@torch.no_grad()
def evaluate_recover_unet(
    model: NoiseRecoverUNet,
    inp_wavs: np.ndarray,
    speech_wavs: np.ndarray,
    noise_wavs: np.ndarray,
    metas: list[dict],
    input_mode: str = "full",
    batch_size: int = 16,
    mean_mag_baseline: np.ndarray | None = None,
    return_preds: bool = False,
    rng_seed: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray] | None]:
    """Evaluate NoiseRecoverUNet comprehensively on held-out clips."""
    model.eval()
    n_items, length = inp_wavs.shape
    pred_logmags = []
    pred_wavs = []

    for s in range(0, n_items, batch_size):
        xb = torch.from_numpy(inp_wavs[s : s + batch_size])
        feats, spec_x = compute_stft_features(xb, input_mode=input_mode, log_floor=LOG_FLOOR, rng_seed=rng_seed)
        raw_cx = _raw_cplx_if_full(spec_x, input_mode)
        lm, cplx = model(feats, raw_cplx_256=raw_cx)
        wav_hat = reconstruct_wav_from_cplx(cplx * CPLX_SCALE, length=length)
        pred_logmags.append(lm.cpu().numpy())
        pred_wavs.append(wav_hat.cpu().numpy())

    pred_lm_all = np.concatenate(pred_logmags, axis=0)   # (N, 256, T)
    pred_wav_all = np.concatenate(pred_wavs, axis=0)     # (N, L)

    rows = []
    clean_pred_energies = []
    noisy_pred_energies = []

    for i in range(n_items):
        m = metas[i]
        cls = m["class"]
        speech = speech_wavs[i]
        noise = noise_wavs[i]
        inp = inp_wavs[i]
        p_wav = pred_wav_all[i]
        p_mag = np.maximum(np.exp(np.clip(pred_lm_all[i], -10.0, 4.0)) - LOG_FLOOR, 0.0)

        p_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(p_mag ** 2)) + 1e-8))
        if cls == "clean":
            clean_pred_energies.append(p_rms_db)
            rows.append({
                "index": i, "class": cls, "category": m["category"],
                "stationary": m["stationary"], "snr_db": m["snr_db"],
                "pred_mag_rms_db": p_rms_db,
            })
            continue
        noisy_pred_energies.append(p_rms_db)

        t_mag = np.abs(stft_np(noise))[:256, :]
        vad_f = frame_vad(speech, rel_thresh_db=-26.0)
        sil_f = ~vad_f
        vad_s = _frame_mask_to_samples(vad_f, length)
        sil_s = ~vad_s

        # Pad/slice time axis to match
        T = min(p_mag.shape[1], t_mag.shape[1], len(vad_f))
        p_mag_t = p_mag[:, :T]
        t_mag_t = t_mag[:, :T]
        vad_f_t = vad_f[:T]
        sil_f_t = sil_f[:T]

        # Magnitude spectrogram metrics
        lsd = log_spectral_distance(p_mag_t, t_mag_t)
        lsd_sp = log_spectral_distance(p_mag_t[:, vad_f_t], t_mag_t[:, vad_f_t]) if vad_f_t.any() else float("nan")
        lsd_sil = log_spectral_distance(p_mag_t[:, sil_f_t], t_mag_t[:, sil_f_t]) if sil_f_t.any() else float("nan")

        p_corr = psd_corr(p_mag_t, t_mag_t)
        p_rmse = psd_rmse_db(p_mag_t, t_mag_t, mean_normalize=True)

        # Frame energy envelope from magnitude spectrogram
        p_env = 10.0 * np.log10(np.mean(p_mag_t ** 2, axis=0) + 1e-10)
        t_env = 10.0 * np.log10(np.mean(t_mag_t ** 2, axis=0) + 1e-10)
        env_c = pearson_corr(p_env, t_env)

        # Spectral-frame 2D log-mag correlation (strictest spectrogram fidelity!)
        lm_corr_2d = pearson_corr(np.log(p_mag_t + LOG_FLOOR), np.log(t_mag_t + LOG_FLOOR))

        # Waveform metrics
        w_sisdr = si_sdr(p_wav, noise)
        w_corr = pearson_corr(p_wav, noise)
        w_corr_sp = pearson_corr(p_wav[vad_s], noise[vad_s]) if vad_s.sum() > 256 else float("nan")
        w_corr_sil = pearson_corr(p_wav[sil_s], noise[sil_s]) if sil_s.sum() > 256 else float("nan")
        w_sisdr_sp = si_sdr(p_wav[vad_s], noise[vad_s]) if vad_s.sum() > 256 else float("nan")
        w_sisdr_sil = si_sdr(p_wav[sil_s], noise[sil_s]) if sil_s.sum() > 256 else float("nan")

        # Direct denoised input vs noise (naive baseline without ML)
        d_sisdr = si_sdr(inp, noise)
        d_corr = pearson_corr(inp, noise)
        d_mag = np.abs(stft_np(inp))[:256, :T]
        d_lsd = log_spectral_distance(d_mag, t_mag_t)

        # Mean-train-spectrum baseline check
        row = {
            "index": i,
            "class": cls,
            "category": m["category"],
            "stationary": bool(m["stationary"]),
            "snr_db": float(m["snr_db"]),
            "speech_cov": float(np.mean(vad_f_t)),
            "pred_mag_rms_db": p_rms_db,
            "lsd_db": lsd,
            "lsd_sp_db": lsd_sp,
            "lsd_sil_db": lsd_sil,
            "psd_corr": p_corr,
            "psd_rmse_db": p_rmse,
            "env_corr": env_c,
            "logmag_corr_2d": lm_corr_2d,
            "wav_sisdr": w_sisdr,
            "wav_corr": w_corr,
            "wav_corr_sp": w_corr_sp,
            "wav_corr_sil": w_corr_sil,
            "wav_sisdr_sp": w_sisdr_sp,
            "wav_sisdr_sil": w_sisdr_sil,
            "naive_sisdr": d_sisdr,
            "naive_corr": d_corr,
            "naive_lsd_db": d_lsd,
        }
        if mean_mag_baseline is not None:
            bm = mean_mag_baseline[:, :T]
            row["base_lsd_db"] = log_spectral_distance(bm, t_mag_t)
            row["base_psd_corr"] = psd_corr(bm, t_mag_t)
            row["base_psd_rmse_db"] = psd_rmse_db(bm, t_mag_t, mean_normalize=True)
            row["base_logmag_corr_2d"] = pearson_corr(np.log(bm + LOG_FLOOR), np.log(t_mag_t + LOG_FLOOR))
        rows.append(row)

    noisy_rows = [r for r in rows if r["class"] != "clean"]
    def _mean(key: str, subset: list[dict] = noisy_rows) -> float:
        vals = [r[key] for r in subset if key in r and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    stat_rows = [r for r in noisy_rows if r["stationary"]]
    nonstat_rows = [r for r in noisy_rows if not r["stationary"]]

    summary = {
        "lsd_db": _mean("lsd_db"),
        "lsd_sp_db": _mean("lsd_sp_db"),
        "lsd_sil_db": _mean("lsd_sil_db"),
        "psd_corr": _mean("psd_corr"),
        "psd_rmse_db": _mean("psd_rmse_db"),
        "env_corr": _mean("env_corr"),
        "logmag_corr_2d": _mean("logmag_corr_2d"),
        "wav_sisdr": _mean("wav_sisdr"),
        "wav_corr": _mean("wav_corr"),
        "wav_corr_sp": _mean("wav_corr_sp"),
        "wav_corr_sil": _mean("wav_corr_sil"),
        "wav_sisdr_sp": _mean("wav_sisdr_sp"),
        "wav_sisdr_sil": _mean("wav_sisdr_sil"),
        "naive_lsd_db": _mean("naive_lsd_db"),
        "naive_sisdr": _mean("naive_sisdr"),
        "base_lsd_db": _mean("base_lsd_db"),
        "base_psd_corr": _mean("base_psd_corr"),
        "base_logmag_corr_2d": _mean("base_logmag_corr_2d"),
        "stat_lsd_db": _mean("lsd_db", stat_rows),
        "stat_wav_sisdr": _mean("wav_sisdr", stat_rows),
        "stat_wav_corr": _mean("wav_corr", stat_rows),
        "stat_env_corr": _mean("env_corr", stat_rows),
        "nonstat_lsd_db": _mean("lsd_db", nonstat_rows),
        "nonstat_wav_sisdr": _mean("wav_sisdr", nonstat_rows),
        "nonstat_wav_corr": _mean("wav_corr", nonstat_rows),
        "nonstat_env_corr": _mean("env_corr", nonstat_rows),
        "clean_pred_rms_db": float(np.mean(clean_pred_energies)) if clean_pred_energies else float("nan"),
        "noisy_pred_rms_db": float(np.mean(noisy_pred_energies)) if noisy_pred_energies else float("nan"),
        "clean_vs_noisy_gap_db": (
            float(np.mean(noisy_pred_energies) - np.mean(clean_pred_energies))
            if clean_pred_energies and noisy_pred_energies
            else float("nan")
        ),
    }
    preds = {"logmag": pred_lm_all, "wav": pred_wav_all} if return_preds else None
    return summary, rows, preds


def train_classifier(
    train_inp: np.ndarray,
    train_labels: np.ndarray,
    val_inp: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int = 10,
    input_mode: str = "full",
    epochs: int = 20,
    batch_size: int = 24,
    lr: float = 2e-3,
    base_ch: int = 20,
    seed: int = 42,
    save_path: Path | None = None,
    verbose: bool = True,
    shuffle_labels: bool = False,
) -> tuple[NoiseClassifierCNN, list[dict[str, float]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if shuffle_labels:
        rng = np.random.default_rng(seed + 777)
        train_labels = train_labels[rng.permutation(len(train_labels))]

    in_ch = input_channels_for_mode(input_mode)
    model = NoiseClassifierCNN(in_ch=in_ch, num_classes=num_classes, base_ch=base_ch, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_ds = TensorDataset(torch.from_numpy(train_inp), torch.from_numpy(train_labels).long())
    va_ds = TensorDataset(torch.from_numpy(val_inp), torch.from_numpy(val_labels).long())
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    best_acc = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for x, y in tr_dl:
            feats, _ = compute_stft_features(x, input_mode=input_mode, log_floor=LOG_FLOOR)
            opt.zero_grad(set_to_none=True)
            logits = model(feats)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x)
            n_tr += len(x)
        sched.step()

        model.eval()
        preds, tgts = [], []
        with torch.no_grad():
            for x, y in va_dl:
                feats, _ = compute_stft_features(x, input_mode=input_mode, log_floor=LOG_FLOOR)
                logits = model(feats)
                preds.append(logits.argmax(dim=-1).cpu().numpy())
                tgts.append(y.cpu().numpy())
        p = np.concatenate(preds)
        t = np.concatenate(tgts)
        acc = float(accuracy_score(t, p))
        history.append({"epoch": ep, "train_loss": tr_loss / max(n_tr, 1), "val_acc": acc, "sec": time.time() - t0})
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"    cls ep {ep:2d}/{epochs}: loss={tr_loss/max(n_tr,1):.3f} val_acc={acc:.3f} ({time.time()-t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "input_mode": input_mode, "base_ch": base_ch, "num_classes": num_classes}, save_path)
    return model, history


@torch.no_grad()
def evaluate_classifier(
    model: NoiseClassifierCNN,
    inp_wavs: np.ndarray,
    labels: np.ndarray,
    input_mode: str = "full",
    clean_class_idx: int = 0,
    batch_size: int = 24,
    rng_seed: int | None = None,
) -> dict[str, Any]:
    model.eval()
    probs_all = []
    for s in range(0, len(inp_wavs), batch_size):
        xb = torch.from_numpy(inp_wavs[s : s + batch_size])
        feats, _ = compute_stft_features(xb, input_mode=input_mode, log_floor=LOG_FLOOR, rng_seed=rng_seed)
        logits = model(feats)
        probs_all.append(F.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    preds = probs.argmax(axis=-1)
    acc = float(accuracy_score(labels, preds))
    mf1 = float(f1_score(labels, preds, average="macro"))
    # Binary: is ANY noise present vs clean?
    is_noisy = (labels != clean_class_idx).astype(int)
    p_noisy = 1.0 - probs[:, clean_class_idx]
    try:
        auroc = float(roc_auc_score(is_noisy, p_noisy))
    except Exception:
        auroc = float("nan")
    cm = confusion_matrix(labels, preds).tolist()
    return {
        "accuracy": acc,
        "macro_f1": mf1,
        "binary_noise_auroc": auroc,
        "confusion_matrix": cm,
        "preds": preds.tolist(),
    }
