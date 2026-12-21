"""Phase 7: Anti-Speech + Anti-Garbage (honest Bayes-MMSE noise recovery).

Solves BOTH failure modes discovered by listening & 3-way energy decomposition:
  1. Speech leakage (exp4 had E_speech = 19-25%).
  2. Random loud hallucinated garbage (exp6 crushed E_speech to 0.7-4.7%, BUT its
     scale-invariant SI-SDR loss pushed E_garbage UP by +8..+22% and hurt wav_LSD
     and silence-gap suppression!).

Direct fixes applied to `wav_hat` itself (not just auxiliary `head_mag`):
  - True (scale-aware) SDR / normalized MSE on `wav_hat` vs `noise_true`
    (Bayes-optimal output when noise is unrecoverable is QUIET, NOT loud hiss!)
  - Direct Log-Mag STFT L1 loss on `STFT(wav_hat)` vs `STFT(noise_true)`
    (forces silent gaps inside intermittent noises like clock_alarm to drop to zero!)
  - Direct Frame-Energy envelope loss on `wav_hat`
  - Anti-speech correlation^2 + speech-dominant bin projection penalty
  - Explicit orthogonal garbage-fraction penalty (E_garbage / E_total)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .audio_utils import SR, frame_energy_db, log_spectral_distance, pearson_corr, si_sdr, stft_np
from .exp3_conditions import _load_unet
from .exp6_antispeech_recovery import torch_abs_corr_sq, torch_speech_mag_leak
from .models import NoiseRecoverUNet, compute_stft_features, reconstruct_wav_from_cplx
from .train_eval import CPLX_SCALE, LOG_FLOOR, _raw_cplx_if_full, _target_stft, load_split_arrays

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
DEMO_DIR = ROOT / "results" / "demo_2pairs_v3_clean"


def decomp_np(rec: np.ndarray, sp: np.ndarray, nz: np.ndarray) -> tuple[float, float, float, float]:
    """Exact orthogonal decomposition onto span(noise, speech) -> (N%, S%, Garbage%, SDR_true_dB)."""
    n = min(len(rec), len(sp), len(nz))
    y = rec[:n] - np.mean(rec[:n])
    yn = float(np.dot(y, y))
    v = nz[:n] - np.mean(nz[:n])
    vn = float(np.dot(v, v))
    if yn < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    s = sp[:n] - np.mean(sp[:n])
    A = np.stack([v, s], axis=1)
    c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    p_n = c[0] * v
    p_s = c[1] * s
    resid = y - A @ c
    e_n = float(np.dot(p_n, p_n) / yn)
    e_s = float(np.dot(p_s, p_s) / yn)
    e_g = float(np.dot(resid, resid) / yn)
    err = y - v
    sdr = 10.0 * np.log10((vn + 1e-12) / (float(np.dot(err, err)) + 1e-12))
    return 100.0 * e_n, 100.0 * e_s, 100.0 * e_g, float(np.clip(sdr, -40.0, 40.0))


def gap_supp_db_np(rec: np.ndarray, nz: np.ndarray) -> float:
    en_n = frame_energy_db(nz)
    en_r = frame_energy_db(rec)
    pk = np.percentile(en_n, 90)
    act = en_n >= pk - 10
    qui = en_n <= pk - 25
    if act.sum() >= 3 and qui.sum() >= 3:
        return float(np.mean(en_r[act]) - np.mean(en_r[qui]))
    return float("nan")


def torch_decomp_and_true_sdr_loss(
    est: torch.Tensor, ref_n: torch.Tensor, ref_s: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (negative bounded true-SDR loss, mean garbage energy fraction) for active-noise clips."""
    y = est - est.mean(dim=-1, keepdim=True)
    v = ref_n - ref_n.mean(dim=-1, keepdim=True)
    s = ref_s - ref_s.mean(dim=-1, keepdim=True)
    vn = (v ** 2).sum(dim=-1)
    active = vn > 1e-6
    if not active.any():
        z = est.new_tensor(0.0)
        return z, z
    ya, va, sa = y[active], v[active], s[active]
    vna = vn[active]
    # True scale-aware MSE / noise power (Bayes-optimal for unrecoverable noise is 0, NOT hiss!)
    err_pow = ((ya - va) ** 2).sum(dim=-1)
    true_sdr = 10.0 * torch.log10((vna + eps) / (err_pow + eps))
    l_sdr = -true_sdr.clamp(-20.0, 25.0).mean()

    # Exact orthogonal garbage fraction relative to span(v, s) via 2x2 Gram solve
    vv = (va * va).sum(dim=-1) + eps
    ss = (sa * sa).sum(dim=-1) + eps
    vs = (va * sa).sum(dim=-1)
    yv = (ya * va).sum(dim=-1)
    ys = (ya * sa).sum(dim=-1)
    det = (vv * ss - vs * vs).clamp(min=eps)
    c_v = (ss * yv - vs * ys) / det
    c_s = (vv * ys - vs * yv) / det
    proj = c_v.unsqueeze(-1) * va + c_s.unsqueeze(-1) * sa
    resid_pow = ((ya - proj) ** 2).sum(dim=-1)
    # Normalize by ||y||^2 + tiny noise floor (so true-silence outputs don't get NaN/inf!)
    y_pow = (ya ** 2).sum(dim=-1)
    g_frac = (resid_pow / (y_pow + 0.02 * vna + eps)).mean()
    return l_sdr, g_frac


def torch_wav_stft_losses(wav_hat: torch.Tensor, noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct log-mag STFT L1 + frame-energy envelope L1 ON `wav_hat` itself!"""
    win = torch.hann_window(512, device=wav_hat.device, dtype=wav_hat.dtype)
    sh = torch.stft(wav_hat, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
    sn = torch.stft(noise, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
    mh = sh.abs()
    mn = sn.abs()
    l_lm = F.l1_loss(torch.log(mh + LOG_FLOOR), torch.log(mn + LOG_FLOOR))
    eh = torch.log(torch.mean(mh ** 2, dim=-2) + 1e-8)
    en = torch.log(torch.mean(mn ** 2, dim=-2) + 1e-8)
    l_env = F.l1_loss(eh, en)
    return l_lm, l_env


def train_clean_noise_unet(
    denoiser: str,
    epochs: int = 12,
    batch_size: int = 32,
    base_ch: int = 16,
    lr: float = 1.5e-3,
    crop_len: int = 16000,
    w_sdr: float = 0.4,
    w_garb: float = 3.0,
    w_sp_corr: float = 8.0,
    w_sp_bin: float = 2.0,
    w_wav_lm: float = 1.2,
    w_wav_env: float = 0.6,
    seed: int = 42,
) -> NoiseRecoverUNet:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = load_split_arrays("train", denoiser)
    va = load_split_arrays("val", denoiser)

    model = NoiseRecoverUNet(in_ch=5, base_ch=base_ch, dropout=0.05)
    old_p = CKPT_DIR / f"exp4_spec_unet_{denoiser}.pt"
    if old_p.exists():
        ck = torch.load(old_p, map_location="cpu", weights_only=True)
        if ck["base_ch"] == base_ch:
            model.load_state_dict(ck["state_dict"])
            print(f"  [warm-start] loaded {old_p.name} (lr={lr:.1e})")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_ds = TensorDataset(torch.from_numpy(tr["input"]), torch.from_numpy(tr["speech"]), torch.from_numpy(tr["noise"]))
    va_ds = TensorDataset(torch.from_numpy(va["input"]), torch.from_numpy(va["speech"]), torch.from_numpy(va["noise"]))
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    best_score = -1e9
    best_state = None

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_sum = 0.0
        n_tr = 0
        for x, s, n in tr_dl:
            if crop_len > 0 and x.shape[1] > crop_len:
                st = int(torch.randint(0, x.shape[1] - crop_len + 1, (1,)).item())
                x, s, n = x[:, st : st + crop_len], s[:, st : st + crop_len], n[:, st : st + crop_len]
            feats, spec_x = compute_stft_features(x, "full", log_floor=LOG_FLOOR)
            raw_cx = _raw_cplx_if_full(spec_x, "full")
            tgt_logmag, tgt_cplx = _target_stft(n)
            _, spec_s = compute_stft_features(s, "mag_only", log_floor=LOG_FLOOR)
            _, spec_n = compute_stft_features(n, "mag_only", log_floor=LOG_FLOOR)

            opt.zero_grad(set_to_none=True)
            pred_lm, pred_cx = model(feats, raw_cplx_256=raw_cx)
            wav_hat = reconstruct_wav_from_cplx(pred_cx * CPLX_SCALE, length=x.shape[1])

            l_mag = F.l1_loss(pred_lm, tgt_logmag)
            l_cplx = F.l1_loss(pred_cx, tgt_cplx) * 2.0
            l_sdr, g_frac = torch_decomp_and_true_sdr_loss(wav_hat, n, s)
            l_wlm, l_wenv = torch_wav_stft_losses(wav_hat, n)
            l_sp_c = torch_abs_corr_sq(wav_hat, s)
            l_sp_b = torch_speech_mag_leak(pred_cx, spec_s[:, :256, :], spec_n[:, :256, :])

            # Strong clean-speech silence penalty!
            is_clean = ((n ** 2).sum(dim=-1) < 1e-8)
            l_clean = (wav_hat[is_clean] ** 2).mean() * 40.0 if is_clean.any() else x.new_tensor(0.0)

            loss = (
                0.3 * l_mag
                + l_cplx
                + w_sdr * l_sdr
                + w_garb * g_frac
                + w_wav_lm * l_wlm
                + w_wav_env * l_wenv
                + w_sp_corr * l_sp_c
                + w_sp_bin * l_sp_b
                + l_clean
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item()) * len(x)
            n_tr += len(x)
        sched.step()

        model.eval()
        ens, ess, egs, sdrs, lsds = [], [], [], [], []
        with torch.no_grad():
            for x, s, n in va_dl:
                feats, spec_x = compute_stft_features(x, "full", log_floor=LOG_FLOOR)
                raw_cx = _raw_cplx_if_full(spec_x, "full")
                _, pred_cx = model(feats, raw_cplx_256=raw_cx)
                wh = reconstruct_wav_from_cplx(pred_cx * CPLX_SCALE, length=x.shape[1]).cpu().numpy()
                s_np, n_np = s.cpu().numpy(), n.cpu().numpy()
                for i in range(len(wh)):
                    if np.mean(n_np[i] ** 2) < 1e-8:
                        continue
                    en, es, eg, sdr = decomp_np(wh[i], s_np[i], n_np[i])
                    ens.append(en); ess.append(es); egs.append(eg); sdrs.append(sdr)
                    lsds.append(log_spectral_distance(np.abs(stft_np(wh[i]))[:256], np.abs(stft_np(n_np[i]))[:256]))
        m_en, m_es, m_eg, m_sdr, m_lsd = map(float, (np.mean(ens), np.mean(ess), np.mean(egs), np.mean(sdrs), np.mean(lsds)))
        # Balanced selection score: maximize true SDR + noise%, penalize speech%, garbage%, and LSD!
        score = m_sdr + 0.08 * m_en - 0.12 * m_es - 0.05 * m_eg - 0.25 * m_lsd
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"    ep {ep:2d}/{epochs}: loss={tr_sum/max(n_tr,1):.3f} | "
                f"N={m_en:4.1f}% S={m_es:4.1f}% G={m_eg:4.1f}% | SDR={m_sdr:+.2f}dB | LSD={m_lsd:.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    out_p = CKPT_DIR / f"exp7_clean_unet_{denoiser}.pt"
    torch.save({"state_dict": model.state_dict(), "input_mode": "full", "base_ch": base_ch}, out_p)
    return model


@torch.no_grad()
def eval_full(model: NoiseRecoverUNet, denoiser: str, batch_size: int = 32) -> tuple[dict, np.ndarray]:
    model.eval()
    te = load_split_arrays("test", denoiser)
    inp, sp, nz, meta = te["input"], te["speech"], te["noise"], te["meta"]
    preds_all = []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        feats, sx = compute_stft_features(xb, "full", log_floor=LOG_FLOOR)
        rcx = _raw_cplx_if_full(sx, "full")
        _, pcx = model(feats, raw_cplx_256=rcx)
        preds_all.append(reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=inp.shape[1]).cpu().numpy())
    preds = np.concatenate(preds_all, axis=0)

    ens, ess, egs, sdrs, sisdrs, rns, rss, envs, gaps, lsds = [], [], [], [], [], [], [], [], [], []
    clean_rms, noisy_rms = [], []
    noise_gt_sp = 0
    cnt = 0
    for i, m in enumerate(meta):
        if m["class"] == "clean":
            clean_rms.append(float(20 * np.log10(np.sqrt(np.mean(preds[i] ** 2)) + 1e-8)))
            continue
        noisy_rms.append(float(20 * np.log10(np.sqrt(np.mean(preds[i] ** 2)) + 1e-8)))
        en, es, eg, sdr = decomp_np(preds[i], sp[i], nz[i])
        ens.append(en); ess.append(es); egs.append(eg); sdrs.append(sdr)
        sn = si_sdr(preds[i], nz[i])
        ss = si_sdr(preds[i], sp[i])
        sisdrs.append(sn)
        rns.append(pearson_corr(preds[i], nz[i]))
        rss.append(abs(pearson_corr(preds[i], sp[i])))
        envs.append(pearson_corr(frame_energy_db(preds[i]), frame_energy_db(nz[i])))
        gp = gap_supp_db_np(preds[i], nz[i])
        if np.isfinite(gp):
            gaps.append(gp)
        lsds.append(log_spectral_distance(np.abs(stft_np(preds[i]))[:256], np.abs(stft_np(nz[i]))[:256]))
        if sn > ss:
            noise_gt_sp += 1
        cnt += 1

    return {
        "denoiser": denoiser,
        "E_noise%": float(np.mean(ens)),
        "E_speech%": float(np.mean(ess)),
        "E_garbage%": float(np.mean(egs)),
        "SDR_true": float(np.mean(sdrs)),
        "SI_SDR_n": float(np.mean(sisdrs)),
        "r_n": float(np.mean(rns)),
        "r_s": float(np.mean(rss)),
        "wav_env_r": float(np.mean(envs)),
        "gap_supp_dB": float(np.mean(gaps)) if gaps else float("nan"),
        "wav_LSD": float(np.mean(lsds)),
        "pct_noise_gt_sp": 100.0 * noise_gt_sp / cnt,
        "clean_gap_db": float(np.mean(noisy_rms) - np.mean(clean_rms)) if clean_rms else float("nan"),
    }, preds


def _save_wav(path: Path, x: np.ndarray, scale: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x.astype(np.float32) * scale, -0.99, 0.99), SR)


def export_v3_pairs(denoisers: list[str], indices: list[int]) -> None:
    """Export honest scale-matched WAVs (same scale as 02_noise_true.wav, max +12dB cap!)."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for pi, idx in enumerate(indices, start=1):
        base = load_split_arrays("test", denoisers[0])
        m = base["meta"][idx]
        sp, nz, mix = base["speech"][idx], base["noise"][idx], base["noisy"][idx]
        pdir = DEMO_DIR / f"pair{pi}_{m['category']}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir.mkdir(parents=True, exist_ok=True)
        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        cscale = 0.85 / pk
        _save_wav(pdir / "01_speech_clean.wav", sp, cscale)
        _save_wav(pdir / "02_noise_true.wav", nz, cscale)
        _save_wav(pdir / "03_noisy_mix.wav", mix, cscale)

        lines = [
            f"Pair {pi}: {m['category']} ({m['class']}) | SNR={m['snr_db']:+.2f} dB | speaker={m['speaker']}",
            "ALL WAVs (01-06) use the SAME honest common gain scale (NO fake peak-blast of quiet hiss!).",
            "*(06b_NEW_v3_norm_* is separately capped at +12 dB max boost only for inspecting weak outputs.)*",
            f"{'Denoiser':16s} | {'Model':6s} | {'N%':>5s} | {'S%':>5s} | {'Garb%':>5s} | {'SDR':>6s} | {'env_r':>5s} | {'gap_dB':>6s} | {'LSD':>5s}",
            "-" * 88,
        ]
        for d in denoisers:
            den = load_split_arrays("test", d)["input"][idx]
            _save_wav(pdir / f"04_denoised_{d}.wav", den, cscale)
            for tag, p, fn in [
                ("OLD_e4", f"results/preds/exp4_diag_{d}_wav.npy", f"05_OLD_{d}.wav"),
                ("v2_e6", f"results/preds/exp6_antispeech_{d}_wav.npy", f"06_v2_antispeech_{d}.wav"),
                ("v3_e7", f"results/preds/exp7_clean_{d}_wav.npy", f"07_v3_clean_{d}.wav"),
            ]:
                wp = Path(p)
                if not wp.exists():
                    continue
                w = np.load(wp)[idx]
                _save_wav(pdir / fn, w, cscale)
                en, es, eg, sdr = decomp_np(w, sp, nz)
                env = pearson_corr(frame_energy_db(w), frame_energy_db(nz))
                gp = gap_supp_db_np(w, nz)
                lsd = log_spectral_distance(np.abs(stft_np(w))[:256], np.abs(stft_np(nz))[:256])
                gp_s = f"{gp:+5.1f}" if np.isfinite(gp) else "  n/a"
                lines.append(f"{d:16s} | {tag:6s} | {en:5.1f} | {es:5.1f} | {eg:5.1f} | {sdr:+5.1f} | {env:5.2f} | {gp_s:>6s} | {lsd:5.1f}")
        txt = "\n".join(lines) + "\n"
        (pdir / "README.txt").write_text(txt, encoding="utf-8")
        print("\n" + txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["noisereduce_stat", "specsub_soft", "deepfilternet", "dns64"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--base-ch", type=int, default=16)
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in args.denoisers:
        print(f"\n=== [Exp7 CleanNoise: Anti-Speech + Anti-Garbage + True-SDR + Wav-STFT] {d} ===", flush=True)
        model = train_clean_noise_unet(d, epochs=args.epochs, base_ch=args.base_ch)
        summ, preds = eval_full(model, d)
        np.save(ROOT / "results" / "preds" / f"exp7_clean_{d}_wav.npy", preds.astype(np.float32))
        rows.append(summ)
        print(
            f"  TEST {d:16s} | N={summ['E_noise%']:4.1f}% S={summ['E_speech%']:4.1f}% G={summ['E_garbage%']:4.1f}% | "
            f"SDR={summ['SDR_true']:+.2f}dB SI-SDR={summ['SI_SDR_n']:+.2f} | env={summ['wav_env_r']:.2f} "
            f"gap={summ['gap_supp_dB']:.1f}dB LSD={summ['wav_LSD']:.2f} | N>S={summ['pct_noise_gt_sp']:.1f}% clean_gap={summ['clean_gap_db']:.1f}dB",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp7_clean_noise_results.csv", index=False)
    print("\n=== Exp7 Summary ===")
    print(df.round(2).to_string(index=False))
    export_v3_pairs(args.denoisers, indices=[27, 257])


if __name__ == "__main__":
    main()
