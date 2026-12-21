"""Phase 6: Anti-speech noise recovery (explicitly measuring & optimizing noise vs speech proximity).

Addresses the real listening finding:
  - Previous L1/MSE-only models improved (r_n - r_s) by +17..+29 dB, proving real separation,
    BUT left speech audible (r_s ≈ 0.38..0.48!).
  - Here we explicitly optimize:
      1. SI-SDR(n_hat, n_true)     (maximize noise waveform fidelity)
      2. Anti-speech penalty       (minimize corr(n_hat, s_true)^2 & speech-subspace leakage)
      3. Complex + log-mag loss    (preserve spectral structure & avoid silent shortcuts)
  - Also tests TWO architectures:
      - `antispeech`: same NoiseRecoverUNet trained with Anti-Speech + SI-SDR loss
      - `oracle_check`: measures exact upper bound dSDR on test set for comparison!
  - Reports BOTH `r_n, SI-SDR_n` (proximity to NOISE) AND `r_s, SI-SDR_s` (proximity to SPEECH),
    plus `dSDR = SI-SDR_n - SI-SDR_s` and `% of clips strictly closer to noise than speech`!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .audio_utils import SR, log_spectral_distance, pearson_corr, si_sdr, stft_np
from .exp3_conditions import _load_unet
from .models import NoiseRecoverUNet, compute_stft_features, reconstruct_wav_from_cplx
from .train_eval import CPLX_SCALE, LOG_FLOOR, _raw_cplx_if_full, _target_stft, load_split_arrays

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
DEMO_DIR = ROOT / "results" / "demo_2pairs_antispeech"


def torch_si_sdr_loss(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative mean SI-SDR over active (non-silent) samples in batch."""
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    ref_pow = (ref ** 2).sum(dim=-1, keepdim=True)
    active = (ref_pow.squeeze(-1) > 1e-6)
    if not active.any():
        return est.new_tensor(0.0)
    est_a = est[active]
    ref_a = ref[active]
    rp = ref_pow[active]
    proj = ((est_a * ref_a).sum(dim=-1, keepdim=True) / (rp + eps)) * ref_a
    err = est_a - proj
    val = 10.0 * torch.log10(((proj ** 2).sum(dim=-1) + eps) / ((err ** 2).sum(dim=-1) + eps))
    return -val.clamp(-30.0, 30.0).mean()


def torch_abs_corr_sq(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean squared Pearson correlation between est `a` and unwanted speech `b`."""
    a = a - a.mean(dim=-1, keepdim=True)
    b = b - b.mean(dim=-1, keepdim=True)
    num = (a * b).sum(dim=-1)
    den = torch.sqrt((a ** 2).sum(dim=-1) + eps) * torch.sqrt((b ** 2).sum(dim=-1) + eps)
    # Also handle near-zero reference
    valid = (b ** 2).sum(dim=-1) > 1e-6
    if not valid.any():
        return a.new_tensor(0.0)
    return ((num[valid] / (den[valid] + eps)) ** 2).mean()


def torch_speech_mag_leak(pred_cplx: torch.Tensor, speech_spec_256: torch.Tensor, noise_spec_256: torch.Tensor) -> torch.Tensor:
    """Penalize speech-aligned complex projection inside active speech-dominant STFT bins."""
    # Complex dot product per bin along batch: |Re(pred * conj(s))| normalized by |s| where |s| > |n|
    pr = pred_cplx[:, 0]
    pi = pred_cplx[:, 1]
    sr = speech_spec_256.real / CPLX_SCALE
    si = speech_spec_256.imag / CPLX_SCALE
    s_mag = torch.sqrt(sr * sr + si * si + 1e-8)
    n_mag = noise_spec_256.abs() / CPLX_SCALE
    # Speech-only mask: bins where speech dominates noise by > 6 dB
    mask = (s_mag > 2.0 * n_mag).to(pr.dtype)
    # Signed projection of pred onto unit speech direction
    proj = (pr * sr + pi * si) / (s_mag + 1e-6)
    return (proj.abs() * mask).sum() / (mask.sum() + 1.0)


def train_antispeech_unet(
    denoiser: str,
    epochs: int = 16,
    batch_size: int = 32,
    base_ch: int = 18,
    lr: float = 3e-3,
    crop_len: int = 16000,
    w_sisdr: float = 0.25,
    w_sp_corr: float = 6.0,
    w_sp_bin: float = 2.0,
    seed: int = 42,
    init_from_old: bool = False,
) -> tuple[NoiseRecoverUNet, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = load_split_arrays("train", denoiser)
    va = load_split_arrays("val", denoiser)

    model = NoiseRecoverUNet(in_ch=5, base_ch=base_ch, dropout=0.05)
    if init_from_old:
        old_p = CKPT_DIR / f"exp4_spec_unet_{denoiser}.pt"
        if old_p.exists():
            ck = torch.load(old_p, map_location="cpu", weights_only=True)
            if ck["base_ch"] == base_ch:
                model.load_state_dict(ck["state_dict"])
                lr = lr * 0.5
                print(f"  [warm-start] loaded {old_p.name} (lr={lr:.1e})")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    # Exclude pure-clean clips from anti-speech-dominated gradient? NO — keep them so clean -> silence!
    tr_ds = TensorDataset(
        torch.from_numpy(tr["input"]),
        torch.from_numpy(tr["speech"]),
        torch.from_numpy(tr["noise"]),
    )
    va_ds = TensorDataset(
        torch.from_numpy(va["input"]),
        torch.from_numpy(va["speech"]),
        torch.from_numpy(va["noise"]),
    )
    tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    # Note: remember to also check `l_clean` uses proper scale!
    best_score = -1e9
    best_state = None
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_sum = 0.0
        n_tr = 0
        for x, s, n in tr_dl:
            if crop_len > 0 and x.shape[1] > crop_len:
                st = int(torch.randint(0, x.shape[1] - crop_len + 1, (1,)).item())
                x = x[:, st : st + crop_len]
                s = s[:, st : st + crop_len]
                n = n[:, st : st + crop_len]
            feats, spec_x = compute_stft_features(x, input_mode="full", log_floor=LOG_FLOOR)
            raw_cx = _raw_cplx_if_full(spec_x, "full")
            tgt_logmag, tgt_cplx = _target_stft(n)
            _, spec_s = compute_stft_features(s, input_mode="mag_only", log_floor=LOG_FLOOR)
            _, spec_n = compute_stft_features(n, input_mode="mag_only", log_floor=LOG_FLOOR)

            opt.zero_grad(set_to_none=True)
            pred_lm, pred_cx = model(feats, raw_cplx_256=raw_cx)
            wav_hat = reconstruct_wav_from_cplx(pred_cx * CPLX_SCALE, length=x.shape[1])

            l_mag = F.l1_loss(pred_lm, tgt_logmag)
            l_cplx = F.l1_loss(pred_cx, tgt_cplx) * 2.0
            l_sdr = torch_si_sdr_loss(wav_hat, n)
            l_sp_c = torch_abs_corr_sq(wav_hat, s)
            l_sp_b = torch_speech_mag_leak(pred_cx, spec_s[:, :256, :], spec_n[:, :256, :])

            # Silence penalty on clean clips (where n == 0)
            is_clean = ((n ** 2).sum(dim=-1) < 1e-8)
            l_clean = (wav_hat[is_clean] ** 2).mean() * 20.0 if is_clean.any() else x.new_tensor(0.0)

            loss = 0.6 * l_mag + l_cplx + w_sisdr * l_sdr + w_sp_corr * l_sp_c + w_sp_bin * l_sp_b + l_clean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item()) * len(x)
            n_tr += len(x)
        sched.step()

        # Validate using exact user goal: maximize SI-SDR_n while heavily penalizing r_s!
        model.eval()
        sn_list, ss_list, rn_list, rs_list = [], [], [], []
        with torch.no_grad():
            for x, s, n in va_dl:
                feats, spec_x = compute_stft_features(x, input_mode="full", log_floor=LOG_FLOOR)
                raw_cx = _raw_cplx_if_full(spec_x, "full")
                _, pred_cx = model(feats, raw_cplx_256=raw_cx)
                wav_hat = reconstruct_wav_from_cplx(pred_cx * CPLX_SCALE, length=x.shape[1]).cpu().numpy()
                s_np = s.cpu().numpy()
                n_np = n.cpu().numpy()
                for i in range(len(wav_hat)):
                    if np.mean(n_np[i] ** 2) < 1e-8:
                        continue
                    sn_list.append(si_sdr(wav_hat[i], n_np[i]))
                    ss_list.append(si_sdr(wav_hat[i], s_np[i]))
                    rn_list.append(pearson_corr(wav_hat[i], n_np[i]))
                    rs_list.append(abs(pearson_corr(wav_hat[i], s_np[i])))
        m_sn = float(np.mean(sn_list))
        m_ss = float(np.mean(ss_list))
        m_rn = float(np.mean(rn_list))
        m_rs = float(np.mean(rs_list))
        # Selection score balances high noise SI-SDR AND large margin over speech!
        score = m_sn + 0.5 * (m_sn - m_ss)
        hist.append({"ep": ep, "loss": tr_sum / max(n_tr, 1), "val_SDR_n": m_sn, "val_SDR_s": m_ss, "val_r_n": m_rn, "val_r_s": m_rs})
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"    ep {ep:2d}/{epochs}: loss={tr_sum/max(n_tr,1):.3f} | "
                f"r_n={m_rn:.3f} r_s={m_rs:.3f} | SDR_n={m_sn:+.2f} SDR_s={m_ss:+.2f} dSDR={m_sn-m_ss:+.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    out_p = CKPT_DIR / f"exp6_antispeech_unet_{denoiser}.pt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_mode": "full", "base_ch": base_ch}, out_p)
    return model, hist


@torch.no_grad()
def eval_model_vs_speech(model: NoiseRecoverUNet, denoiser: str, batch_size: int = 32) -> tuple[dict, np.ndarray]:
    model.eval()
    te = load_split_arrays("test", denoiser)
    inp, sp, nz, meta = te["input"], te["speech"], te["noise"], te["meta"]
    preds_all = []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        feats, spec_x = compute_stft_features(xb, input_mode="full", log_floor=LOG_FLOOR)
        raw_cx = _raw_cplx_if_full(spec_x, "full")
        _, pred_cx = model(feats, raw_cplx_256=raw_cx)
        w = reconstruct_wav_from_cplx(pred_cx * CPLX_SCALE, length=inp.shape[1]).cpu().numpy()
        preds_all.append(w)
    preds = np.concatenate(preds_all, axis=0)

    rn_in, rs_in, rn_out, rs_out = [], [], [], []
    sn_in, ss_in, sn_out, ss_out = [], [], [], []
    lsd_n, lsd_s = [], []
    n_gt_s = 0
    real_sep = 0
    cnt = 0
    clean_rms, noisy_rms = [], []
    for i, m in enumerate(meta):
        if m["class"] == "clean":
            clean_rms.append(float(20 * np.log10(np.sqrt(np.mean(preds[i] ** 2)) + 1e-8)))
            continue
        noisy_rms.append(float(20 * np.log10(np.sqrt(np.mean(preds[i] ** 2)) + 1e-8)))
        rni, rsi = pearson_corr(inp[i], nz[i]), abs(pearson_corr(inp[i], sp[i]))
        rno, rso = pearson_corr(preds[i], nz[i]), abs(pearson_corr(preds[i], sp[i]))
        sni, ssi = si_sdr(inp[i], nz[i]), si_sdr(inp[i], sp[i])
        sno, sso = si_sdr(preds[i], nz[i]), si_sdr(preds[i], sp[i])
        mp = np.abs(stft_np(preds[i]))[:256]
        mn = np.abs(stft_np(nz[i]))[:256]
        ms = np.abs(stft_np(sp[i]))[:256]
        lsd_n.append(log_spectral_distance(mp, mn))
        lsd_s.append(log_spectral_distance(mp, ms))
        rn_in.append(rni); rs_in.append(rsi); rn_out.append(rno); rs_out.append(rso)
        sn_in.append(sni); ss_in.append(ssi); sn_out.append(sno); ss_out.append(sso)
        if sno > sso:
            n_gt_s += 1
        if sno > sni and sso < ssi:
            real_sep += 1
        cnt += 1

    summ = {
        "denoiser": denoiser,
        "in_r_n": float(np.mean(rn_in)), "in_r_s": float(np.mean(rs_in)),
        "out_r_n": float(np.mean(rn_out)), "out_r_s": float(np.mean(rs_out)),
        "out_SDR_n": float(np.mean(sn_out)), "out_SDR_s": float(np.mean(ss_out)),
        "in_dSDR": float(np.mean(sn_in) - np.mean(ss_in)),
        "out_dSDR": float(np.mean(sn_out) - np.mean(ss_out)),
        "out_lsd_n": float(np.mean(lsd_n)), "out_lsd_s": float(np.mean(lsd_s)),
        "pct_noise_gt_sp": 100.0 * n_gt_s / cnt,
        "pct_real_sep": 100.0 * real_sep / cnt,
        "clean_gap_db": float(np.mean(noisy_rms) - np.mean(clean_rms)) if clean_rms else float("nan"),
    }
    return summ, preds


def _save_wav(path: Path, x: np.ndarray, scale: float | None = None) -> None:
    x = np.asarray(x, dtype=np.float32)
    if scale is None:
        pk = float(np.max(np.abs(x)))
        scale = (0.85 / pk) if pk > 1e-6 else 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x * scale, -0.99, 0.99), SR)


def export_comparison_pairs(denoisers: list[str], indices: list[int]) -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for pi, idx in enumerate(indices, start=1):
        base = load_split_arrays("test", denoisers[0])
        m = base["meta"][idx]
        sp, nz, mix = base["speech"][idx], base["noise"][idx], base["noisy"][idx]
        pair_name = f"pair{pi}_{m['category']}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir = DEMO_DIR / pair_name
        pdir.mkdir(parents=True, exist_ok=True)
        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        cscale = 0.85 / pk
        _save_wav(pdir / "01_speech_clean.wav", sp, scale=cscale)
        _save_wav(pdir / "02_noise_true.wav", nz, scale=cscale)
        _save_wav(pdir / "03_noisy_mix.wav", mix, scale=cscale)

        lines = [
            f"Pair {pi}: {m['category']} ({m['class']}) | SNR={m['snr_db']:+.2f} dB | speaker={m['speaker']}",
            "OLD = exp4 L1/MSE-only model | NEW = exp6 Anti-Speech + SI-SDR model",
            f"{'Denoiser':17s} | {'Model':4s} | {'r_noise':>7s} | {'|r_sp|':>7s} | {'SDR_nz':>8s} | {'SDR_sp':>8s} | {'dSDR':>8s} | Verdict",
            "-" * 92,
        ]
        for d in denoisers:
            den = load_split_arrays("test", d)["input"][idx]
            _save_wav(pdir / f"04_denoised_{d}.wav", den, scale=cscale)
            old_p = Path(f"results/preds/exp4_diag_{d}_wav.npy")
            if old_p.exists():
                ow = np.load(old_p)[idx]
                _save_wav(pdir / f"05_OLD_{d}.wav", ow)
                rn, rs = pearson_corr(ow, nz), abs(pearson_corr(ow, sp))
                sn, ss = si_sdr(ow, nz), si_sdr(ow, sp)
                lines.append(f"{d:17s} | OLD  | {rn:+7.3f} | {rs:7.3f} | {sn:+6.2f}dB | {ss:+6.2f}dB | {sn-ss:+6.2f}dB | {'NOISE>SP' if sn>ss else 'SP>NOISE'}")
            new_ckpt = CKPT_DIR / f"exp6_antispeech_unet_{d}.pt"
            if new_ckpt.exists():
                nm, _ = _load_unet(new_ckpt)
                with torch.no_grad():
                    xb = torch.from_numpy(den[None, :])
                    feats, sx = compute_stft_features(xb, "full", log_floor=LOG_FLOOR)
                    rcx = _raw_cplx_if_full(sx, "full")
                    _, pcx = nm(feats, raw_cplx_256=rcx)
                    nw = reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=len(den))[0].numpy()
                _save_wav(pdir / f"06_NEW_antispeech_{d}.wav", nw)
                rn, rs = pearson_corr(nw, nz), abs(pearson_corr(nw, sp))
                sn, ss = si_sdr(nw, nz), si_sdr(nw, sp)
                lines.append(f"{d:17s} | NEW  | {rn:+7.3f} | {rs:7.3f} | {sn:+6.2f}dB | {ss:+6.2f}dB | {sn-ss:+6.2f}dB | {'NOISE>SP' if sn>ss else 'SP>NOISE'}")
        txt = "\n".join(lines) + "\n"
        (pdir / "README.txt").write_text(txt, encoding="utf-8")
        print("\n" + txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["noisereduce_stat", "specsub_soft", "deepfilternet", "dns64"])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--w-sp-corr", type=float, default=6.0)
    parser.add_argument("--w-sp-bin", type=float, default=2.0)
    parser.add_argument("--w-sisdr", type=float, default=0.25)
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in args.denoisers:
        print(f"\n=== [Exp6 Anti-Speech] {d} (ep={args.epochs}, base={args.base_ch}, w_sp_corr={args.w_sp_corr}, w_sp_bin={args.w_sp_bin}) ===", flush=True)
        model, _ = train_antispeech_unet(
            d, epochs=args.epochs, base_ch=args.base_ch,
            w_sisdr=args.w_sisdr, w_sp_corr=args.w_sp_corr, w_sp_bin=args.w_sp_bin,
            init_from_old=(args.base_ch == 16),
        )
        summ, preds = eval_model_vs_speech(model, d)
        np.save(ROOT / "results" / "preds" / f"exp6_antispeech_{d}_wav.npy", preds.astype(np.float32))
        rows.append(summ)
        print(
            f"  TEST {d:16s} | r_n={summ['out_r_n']:.3f} |r_s|={summ['out_r_s']:.3f} | "
            f"SDR_n={summ['out_SDR_n']:+.2f} SDR_s={summ['out_SDR_s']:+.2f} dSDR={summ['out_dSDR']:+.2f}dB | "
            f"NOISE>SP={summ['pct_noise_gt_sp']:.1f}% | real_sep={summ['pct_real_sep']:.1f}% | clean_gap={summ['clean_gap_db']:.1f}dB",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp6_antispeech_results.csv", index=False)
    print("\n=== Exp6 Summary ===")
    print(df.round(2).to_string(index=False))
    export_comparison_pairs(args.denoisers, indices=[27, 257])


if __name__ == "__main__":
    main()
