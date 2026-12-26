"""Phase 9+ losses: non-saturating orthogonal anti-speech / anti-garbage + MR-STFT.

Fixes the two core loss bugs discovered in `exp7`/`exp8`:
  1. Direct `log-mag L1` on `wav_hat` forced models to hallucinate loud orthogonal
     garbage whenever a denoiser destroyed the phase/waveform of the noise.
     Here `Multi-Resolution STFT` is applied ONLY to:
       - the recoverable foreground speech estimate `s_hat` (Stage 1), and
       - the auxiliary spectral-magnitude head `log_mag_hat` (for LSD / fingerprinting).
  2. The ratio penalty `resid_pow / (y_pow + 0.02 * vna)` saturated toward 1.0 when
     garbage grew loud, losing its restoring gradient.
     Here `l_garb_abs = resid_pow / vna` and `l_sp_abs = proj_s_pow / vna` are
     quadratic and non-saturating on the exact same scale as normalized MSE / True-SDR.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LOG_FLOOR = 1e-4


def _stft_mag(wav: torch.Tensor, n_fft: int, hop_length: int) -> torch.Tensor:
    win = torch.hann_window(n_fft, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    return spec[:, :-1, :].abs()


def multi_res_stft_loss(
    est: torch.Tensor,
    ref: torch.Tensor,
    configs: tuple[tuple[int, int], ...] = ((256, 64), (512, 128), (1024, 256)),
    eps: float = 1e-6,
) -> torch.Tensor:
    """Multi-resolution spectral convergence + log-magnitude L1 loss."""
    total = est.new_tensor(0.0)
    for n_fft, hop in configs:
        me = _stft_mag(est, n_fft, hop)
        mr = _stft_mag(ref, n_fft, hop)
        sc = torch.linalg.norm(mr - me, dim=(-2, -1)) / (torch.linalg.norm(mr, dim=(-2, -1)) + eps)
        lm = (torch.log(me + LOG_FLOOR) - torch.log(mr + LOG_FLOOR)).abs().mean(dim=(-2, -1))
        total = total + (sc.mean() + lm.mean())
    return total / float(len(configs))


def torch_ortho_decomp_losses(
    est: torch.Tensor,
    ref_n: torch.Tensor,
    ref_s: torch.Tensor,
    eps: float = 1e-8,
    max_ratio: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Scale-aware True-SDR, normalized MSE, non-saturating garbage & speech leakage.

    All energy ratios are normalized by true noise power `||ref_n||^2` so loud garbage
    NEVER saturates its gradient.
    """
    y = est - est.mean(dim=-1, keepdim=True)
    v = ref_n - ref_n.mean(dim=-1, keepdim=True)
    s = ref_s - ref_s.mean(dim=-1, keepdim=True)
    vn = (v ** 2).sum(dim=-1)
    active = vn > 1e-6
    if not active.any():
        z = est.new_tensor(0.0)
        return {
            "l_sdr": z,
            "l_nmse": z,
            "l_garb_abs": z,
            "l_sp_abs": z,
            "l_sp_corr": z,
        }

    ya, va, sa = y[active], v[active], s[active]
    vna = vn[active]

    err_pow = ((ya - va) ** 2).sum(dim=-1)
    true_sdr = 10.0 * torch.log10((vna + eps) / (err_pow + eps))
    l_sdr = -true_sdr.clamp(-25.0, 25.0).mean()
    l_nmse = (err_pow / (vna + eps)).clamp(max=max_ratio).mean()

    # Exact 2x2 Gram projection onto span(v, s) with collinearity guard
    vv = (va * va).sum(dim=-1) + eps
    ss = (sa * sa).sum(dim=-1) + eps
    vs = (va * sa).sum(dim=-1)
    det_raw = vv * ss - vs * vs
    det_min = 1e-4 * vv * ss + eps
    det = torch.maximum(det_raw, det_min)
    yv = (ya * va).sum(dim=-1)
    ys = (ya * sa).sum(dim=-1)

    has_s = ss > 1e-6
    c_v = torch.where(has_s, (ss * yv - vs * ys) / det, yv / vv)
    c_s = torch.where(has_s, (vv * ys - vs * yv) / det, torch.zeros_like(yv))

    proj_n = c_v.unsqueeze(-1) * va
    proj_s = c_s.unsqueeze(-1) * sa
    resid = ya - (proj_n + proj_s)

    resid_pow = (resid ** 2).sum(dim=-1)
    sp_pow = (proj_s ** 2).sum(dim=-1)

    # Non-saturating penalties scaled to true noise energy
    l_garb_abs = (resid_pow / (vna + eps)).clamp(max=max_ratio).mean()
    l_sp_abs = (sp_pow / (vna + eps)).clamp(max=max_ratio).mean()

    # Scale-invariant foreground-speech correlation^2 (prevents quiet speech bleed too)
    y_pow = (ya ** 2).sum(dim=-1)
    corr_sq = (ys ** 2) / ((y_pow + eps) * ss)
    l_sp_corr = corr_sq[has_s].mean() if has_s.any() else est.new_tensor(0.0)

    return {
        "l_sdr": l_sdr,
        "l_nmse": l_nmse,
        "l_garb_abs": l_garb_abs,
        "l_sp_abs": l_sp_abs,
        "l_sp_corr": l_sp_corr,
    }


def speech_bin_leak_loss(
    pred_spec_256: torch.Tensor,
    speech_spec_256: torch.Tensor,
    noise_spec_256: torch.Tensor,
    dom_ratio: float = 2.0,
) -> torch.Tensor:
    """Penalize speech-aligned complex energy in bins where `|S_fg| > dom_ratio * |N|`."""
    pr = pred_spec_256[:, 0]
    pi = pred_spec_256[:, 1]
    sr = speech_spec_256.real
    si = speech_spec_256.imag
    s_mag = torch.sqrt(sr * sr + si * si + 1e-8)
    n_mag = noise_spec_256.abs()
    mask = (s_mag > dom_ratio * n_mag).to(pr.dtype)
    proj = (pr * sr + pi * si) / (s_mag + 1e-6)
    return (proj.abs() * mask).sum() / (mask.sum() + 1.0)


def complex_compressed_l1(pred_cplx: torch.Tensor, tgt_spec_256: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Power-compressed complex STFT L1 (keeps weak noise floors balanced with loud peaks)."""
    tgt_c = torch.stack([tgt_spec_256.real, tgt_spec_256.imag], dim=1)
    pm = torch.sqrt(pred_cplx[:, 0] ** 2 + pred_cplx[:, 1] ** 2 + 1e-10)
    tm = torch.sqrt(tgt_c[:, 0] ** 2 + tgt_c[:, 1] ** 2 + 1e-10)
    pc = pred_cplx * (pm.pow(p - 1.0)).unsqueeze(1)
    tc = tgt_c * (tm.pow(p - 1.0)).unsqueeze(1)
    return F.l1_loss(pc, tc)


def compute_noise_loss(
    wav_hat: torch.Tensor,
    noise: torch.Tensor,
    speech: torch.Tensor,
    pred_cplx_256: torch.Tensor,
    pred_logmag: torch.Tensor | None = None,
    s_hat: torch.Tensor | None = None,
    w_nmse: float = 2.0,
    w_sdr: float = 0.25,
    w_cplx: float = 0.8,
    w_garb_abs: float = 0.65,
    w_sp_abs: float = 2.5,
    w_sp_corr: float = 3.0,
    w_sp_bin: float = 1.0,
    w_clean: float = 2.0,
    w_aux_mag: float = 0.25,
    w_stage1_s: float = 1.0,
    clean_ref_rms: float = 0.01,
    sp_bin_mode: str = "legacy",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined honest Bayes-MMSE anti-speech / anti-garbage loss (optional Stage 1 s_hat loss)."""
    win = torch.hann_window(512, device=wav_hat.device, dtype=wav_hat.dtype)
    spec_n = torch.stft(noise, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]
    spec_s = torch.stft(speech, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)[:, :256, :]

    d = torch_ortho_decomp_losses(wav_hat, noise, speech)
    active = (noise ** 2).sum(dim=-1) > 1e-6

    l_cplx = complex_compressed_l1(pred_cplx_256[active], spec_n[active]) if active.any() else wav_hat.new_tensor(0.0)
    if sp_bin_mode not in ("legacy", "residual", "off"):
        raise ValueError(f"Unknown sp_bin_mode: {sp_bin_mode}")
    l_sp_bin = wav_hat.new_tensor(0.0)
    if sp_bin_mode != "off" and active.any():
        pred = pred_cplx_256[active]
        if sp_bin_mode == "residual":
            target = spec_n[active]
            pred = pred - torch.stack((target.real, target.imag), dim=1)
        l_sp_bin = speech_bin_leak_loss(pred, spec_s[active], spec_n[active])

    is_clean = ~active
    if is_clean.any():
        clean_raw = (wav_hat[is_clean] ** 2).mean() / (clean_ref_rms ** 2)
    else:
        clean_raw = wav_hat.new_tensor(0.0)
    l_clean = clean_raw.clamp(max=50.0)

    l_aux_mag = wav_hat.new_tensor(0.0)
    if pred_logmag is not None and active.any():
        tgt_lm = torch.log(spec_n[active].abs() + LOG_FLOOR)
        l_aux_mag = F.l1_loss(pred_logmag[active], tgt_lm)

    l_s1 = wav_hat.new_tensor(0.0)
    if s_hat is not None:
        s_pow = (speech ** 2).sum(dim=-1)
        s_act = s_pow > 1e-6
        if s_act.any():
            sh_a, sp_a, spa_p = s_hat[s_act], speech[s_act], s_pow[s_act]
            s_err = ((sh_a - sp_a) ** 2).sum(dim=-1)
            s_nmse = (s_err / (spa_p + 1e-8)).clamp(max=10.0).mean()
            s_sdr = -10.0 * torch.log10((spa_p + 1e-8) / (s_err + 1e-8)).clamp(-25.0, 25.0).mean()
            s_mr = multi_res_stft_loss(sh_a, sp_a, configs=((256, 64), (512, 128)))
            l_s1 = s_nmse + 0.15 * s_sdr + 0.30 * s_mr

    total = (
        w_nmse * d["l_nmse"]
        + w_sdr * d["l_sdr"]
        + w_cplx * l_cplx
        + w_garb_abs * d["l_garb_abs"]
        + w_sp_abs * d["l_sp_abs"]
        + w_sp_corr * d["l_sp_corr"]
        + w_sp_bin * l_sp_bin
        + w_clean * l_clean
        + w_aux_mag * l_aux_mag
        + w_stage1_s * l_s1
    )
    stats = {
        "loss": float(total.detach().item()),
        "nmse": float(d["l_nmse"].detach().item()),
        "sdr": float(d["l_sdr"].detach().item()),
        "garb": float(d["l_garb_abs"].detach().item()),
        "sp_abs": float(d["l_sp_abs"].detach().item()),
        "sp_corr": float(d["l_sp_corr"].detach().item()),
        "sp_bin": float(l_sp_bin.detach().item()),
        "clean": float(l_clean.detach().item()),
        "clean_count": int(is_clean.sum().item()),
        "clean_raw": float(clean_raw.detach().item()),
        "clean_clamped": bool(clean_raw.detach().item() > 50.0),
        "s1": float(l_s1.detach().item()),
    }
    return total, stats
