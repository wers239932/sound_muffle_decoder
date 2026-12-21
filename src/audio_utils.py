"""Audio utilities: STFT, mixing, VAD masks, and evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy import signal

SR = 16000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512


def stft_np(
    x: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> np.ndarray:
    """Compute complex STFT with Hann window matching PyTorch torch.stft(center=True)."""
    x = np.asarray(x, dtype=np.float32)
    win = np.hanning(win_length + 1)[:-1].astype(np.float32)
    pad = n_fft // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    # Frame using stride tricks
    n_frames = 1 + (len(x_pad) - n_fft) // hop_length
    strides = (x_pad.strides[0] * hop_length, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_frames, n_fft), strides=strides
    )
    windowed = frames * win[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=-1).T  # (F, T)
    return spec.astype(np.complex64)


def istft_np(
    spec: np.ndarray,
    length: int | None = None,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
) -> np.ndarray:
    """Inverse STFT matching stft_np (periodic Hann, COLA overlap-add)."""
    win = np.hanning(win_length + 1)[:-1].astype(np.float32)
    n_frames = spec.shape[1]
    out_len = (n_frames - 1) * hop_length + n_fft
    y = np.zeros(out_len, dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=-1)
    win_sq = win.astype(np.float64) ** 2
    for t in range(n_frames):
        s = t * hop_length
        y[s : s + n_fft] += frames[t] * win
        wsum[s : s + n_fft] += win_sq
    mask = wsum > 1e-8
    y[mask] /= wsum[mask]
    pad = n_fft // 2
    if length is not None:
        return y[pad : pad + length].astype(np.float32)
    return y[pad:-pad].astype(np.float32)


def resample_exact(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality rational polyphase resampling with length adjustment."""
    x = np.asarray(x, dtype=np.float32)
    if orig_sr == target_sr:
        return x
    g = int(np.gcd(orig_sr, target_sr))
    up, down = target_sr // g, orig_sr // g
    y = signal.resample_poly(x, up, down).astype(np.float32)
    expected = int(round(len(x) * target_sr / orig_sr))
    if len(y) > expected:
        y = y[:expected]
    elif len(y) < expected:
        y = np.pad(y, (0, expected - len(y)))
    return y


def align_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if len(x) == target_len:
        return x.astype(np.float32)
    if len(x) > target_len:
        return x[:target_len].astype(np.float32)
    return np.pad(x, (0, target_len - len(x))).astype(np.float32)


def rms(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + eps))


def active_rms(x: np.ndarray, frame_len: int = 400, hop_len: int = 128, rel_thresh_db: float = -28.0) -> float:
    """RMS computed only over active frames (avoids under-estimating intermittent signals)."""
    act = frame_vad(x, frame_len=frame_len, hop_len=hop_len, rel_thresh_db=rel_thresh_db)
    if act.any():
        sel = x[np.repeat(act, hop_len)[: len(x)]]
        if len(sel) > 0:
            return rms(sel)
    return rms(x)


def measure_effective_snr_db(speech: np.ndarray, noise: np.ndarray, eps: float = 1e-12) -> tuple[float, float]:
    """Return (active_speech_vs_full_noise_dB, active_speech_vs_active_noise_dB)."""
    sr_act = active_rms(speech)
    nr_full = rms(noise, eps=eps)
    nr_act = active_rms(noise)
    full_db = float(20.0 * np.log10((sr_act + eps) / (nr_full + eps)))
    act_db = float(20.0 * np.log10((sr_act + eps) / (nr_act + eps)))
    return full_db, act_db


def snr_bucket(snr_db: float) -> str:
    if snr_db < 0.0:
        return "low(<0dB)"
    if snr_db < 6.0:
        return "mid(0..6dB)"
    return "high(>=6dB)"


def mix_at_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    target_rms: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix speech and noise at exact SNR (computed over full clip or active region)."""
    s = speech.astype(np.float32).copy()
    n = noise.astype(np.float32).copy()
    s_rms = rms(s)
    if s_rms > 1e-8:
        s = s * (target_rms / s_rms)
    n_rms = rms(n)
    if n_rms > 1e-8:
        desired_n_rms = rms(s) / (10.0 ** (snr_db / 20.0)) if s_rms > 1e-8 else target_rms
        n = n * (desired_n_rms / n_rms)
    y = s + n
    # Prevent clipping while keeping exact relative scale
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        scale = 0.99 / peak
        s *= scale
        n *= scale
        y *= scale
    return y.astype(np.float32), s.astype(np.float32), n.astype(np.float32)


def mix_at_active_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    target_active_rms: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix using active speech RMS (so sparse speech isn't artificially quieter)."""
    s = speech.astype(np.float32).copy()
    n = noise.astype(np.float32).copy()
    act = frame_vad(s, frame_len=400, hop_len=128)
    s_act = s[np.repeat(act, 128)[: len(s)]] if act.any() else s
    s_rms = rms(s_act)
    if s_rms > 1e-8:
        s *= target_active_rms / s_rms
    n_rms = rms(n)
    if n_rms > 1e-8:
        desired_n_rms = target_active_rms / (10.0 ** (snr_db / 20.0))
        n *= desired_n_rms / n_rms
    y = s + n
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        scale = 0.99 / peak
        s *= scale
        n *= scale
        y *= scale
    return y.astype(np.float32), s.astype(np.float32), n.astype(np.float32)


def frame_vad(
    speech: np.ndarray,
    frame_len: int = N_FFT,
    hop_len: int = HOP_LENGTH,
    rel_thresh_db: float = -28.0,
    abs_floor: float = 1e-4,
) -> np.ndarray:
    """Boolean per-frame speech activity mask aligned with stft_np frames."""
    x = np.asarray(speech, dtype=np.float32)
    pad = frame_len // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (len(x_pad) - frame_len) // hop_len
    strides = (x_pad.strides[0] * hop_len, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_frames, frame_len), strides=strides
    )
    energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=-1) + 1e-12)
    peak = float(np.percentile(energy, 95))
    thresh = max(abs_floor, peak * (10.0 ** (rel_thresh_db / 20.0)))
    return energy >= thresh


def frame_energy_db(
    x: np.ndarray,
    frame_len: int = N_FFT,
    hop_len: int = HOP_LENGTH,
    eps: float = 1e-10,
) -> np.ndarray:
    """Per-frame RMS energy in dB aligned with stft_np frames."""
    x = np.asarray(x, dtype=np.float32)
    pad = frame_len // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (len(x_pad) - frame_len) // hop_len
    strides = (x_pad.strides[0] * hop_len, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_frames, frame_len), strides=strides
    )
    e = np.mean(frames.astype(np.float64) ** 2, axis=-1)
    return (10.0 * np.log10(e + eps)).astype(np.float32)


def si_sdr(est: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-invariant signal-to-distortion ratio (dB)."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = min(len(est), len(ref))
    est = est[:n] - np.mean(est[:n])
    ref = ref[:n] - np.mean(ref[:n])
    ref_pow = np.dot(ref, ref)
    if ref_pow < eps or np.dot(est, est) < eps:
        return -40.0
    alpha = np.dot(est, ref) / (ref_pow + eps)
    target = alpha * ref
    noise = est - target
    val = 10.0 * np.log10((np.dot(target, target) + eps) / (np.dot(noise, noise) + eps))
    return float(np.clip(val, -40.0, 60.0))


def best_lag_corr(est: np.ndarray, ref: np.ndarray, max_lag: int = 512) -> tuple[float, int]:
    """Compute peak Pearson correlation allowing small sample shift (for latency-inducing denoisers)."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    n = min(len(est), len(ref))
    est = est[:n] - est[:n].mean()
    ref = ref[:n] - ref[:n].mean()
    denom = np.linalg.norm(est) * np.linalg.norm(ref)
    if denom < 1e-12:
        return 0.0, 0
    corr = signal.correlate(est, ref, mode="full", method="fft") / denom
    mid = n - 1
    lo = max(0, mid - max_lag)
    hi = min(len(corr), mid + max_lag + 1)
    seg = corr[lo:hi]
    idx = int(np.argmax(np.abs(seg)))
    return float(seg[idx]), idx + lo - mid


def pearson_corr(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = min(len(a), len(b))
    a = a[:n] - a[:n].mean()
    b = b[:n] - b[:n].mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < eps:
        return 0.0
    return float(np.dot(a, b) / denom)


def log_spectral_distance(
    est_mag: np.ndarray,
    ref_mag: np.ndarray,
    floor_db: float = -60.0,
) -> float:
    """Mean frame-wise Log-Spectral Distance (dB) between magnitude spectrograms (F, T)."""
    eps = 10.0 ** (floor_db / 20.0)
    e_db = 20.0 * np.log10(np.maximum(est_mag, eps))
    r_db = 20.0 * np.log10(np.maximum(ref_mag, eps))
    return float(np.mean(np.sqrt(np.mean((e_db - r_db) ** 2, axis=0))))


def psd_corr(est_mag: np.ndarray, ref_mag: np.ndarray) -> float:
    """Correlation of time-averaged log-power spectral density (spectral shape match)."""
    e_psd = np.log10(np.mean(np.square(est_mag, dtype=np.float64), axis=1) + 1e-12)
    r_psd = np.log10(np.mean(np.square(ref_mag, dtype=np.float64), axis=1) + 1e-12)
    return pearson_corr(e_psd, r_psd)


def psd_rmse_db(est_mag: np.ndarray, ref_mag: np.ndarray, mean_normalize: bool = True) -> float:
    """RMSE (dB) of time-averaged PSD (optionally shape-only, mean-normalized)."""
    e_db = 10.0 * np.log10(np.mean(np.square(est_mag, dtype=np.float64), axis=1) + 1e-12)
    r_db = 10.0 * np.log10(np.mean(np.square(ref_mag, dtype=np.float64), axis=1) + 1e-12)
    if mean_normalize:
        e_db = e_db - e_db.mean()
        r_db = r_db - r_db.mean()
    return float(np.sqrt(np.mean((e_db - r_db) ** 2)))


def align_waveform_by_lag(est: np.ndarray, ref: np.ndarray, max_lag: int = 512) -> tuple[np.ndarray, int]:
    """Align est to ref using cross-correlation (to compensate constant denoiser latency)."""
    _, lag = best_lag_corr(est, ref, max_lag=max_lag)
    if lag == 0:
        return est, 0
    out = np.zeros_like(est)
    if lag > 0:
        out[:-lag] = est[lag:]
    else:
        out[-lag:] = est[:lag]
    return out, lag


def align_by_reference(x: np.ndarray, ref: np.ndarray, max_lag: int = 1024) -> tuple[np.ndarray, int]:
    """Align processed signal x to unprocessed speech/noisy ref."""
    return align_waveform_by_lag(x, ref, max_lag=max_lag)


def generate_synthetic_noise(kind: str, length: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Generate clean stationary/semi-stationary synthetic noises."""
    if kind == "white":
        x = rng.standard_normal(length)
    elif kind == "pink":
        # 1/f shaping in FFT domain
        w = rng.standard_normal(length)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(length, d=1.0 / sr)
        scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
        x = np.fft.irfft(spec * scale, n=length)
    elif kind == "brown":
        w = rng.standard_normal(length)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(length, d=1.0 / sr)
        scale = 1.0 / np.maximum(freqs, 20.0) ** 1.0
        x = np.fft.irfft(spec * scale, n=length)
    elif kind == "hum":
        f0 = float(rng.choice([50.0, 60.0]))
        t = np.arange(length, dtype=np.float64) / sr
        phase0 = rng.uniform(0, 2 * np.pi)
        x = np.zeros(length, dtype=np.float64)
        for h in range(1, 8):
            amp = (1.0 / h) * rng.uniform(0.6, 1.4)
            x += amp * np.sin(2 * np.pi * f0 * h * t + phase0 * h + rng.uniform(-0.2, 0.2))
        x += 0.15 * rng.standard_normal(length)
    elif kind == "fan":
        # Band-limited pink noise with slow blade-pass amplitude modulation
        w = rng.standard_normal(length)
        b, a = signal.butter(3, [80.0 / (sr / 2), 1600.0 / (sr / 2)], btype="band")
        base = signal.filtfilt(b, a, w)
        t = np.arange(length, dtype=np.float64) / sr
        mod_f = rng.uniform(8.0, 22.0)
        mod = 1.0 + rng.uniform(0.15, 0.45) * np.sin(2 * np.pi * mod_f * t + rng.uniform(0, 2 * np.pi))
        tone_f = rng.uniform(110.0, 260.0)
        tone = rng.uniform(0.05, 0.25) * np.sin(2 * np.pi * tone_f * t + rng.uniform(0, 2 * np.pi))
        x = base * mod + tone * np.std(base)
    elif kind == "narrowband_sweep":
        t = np.arange(length, dtype=np.float64) / sr
        f_lo = rng.uniform(350.0, 900.0)
        f_hi = rng.uniform(1400.0, 3200.0)
        mod_f = rng.uniform(0.3, 1.8)
        inst_f = 0.5 * (f_lo + f_hi) + 0.5 * (f_hi - f_lo) * np.sin(2 * np.pi * mod_f * t + rng.uniform(0, 2 * np.pi))
        phase = 2 * np.pi * np.cumsum(inst_f) / sr
        x = np.sin(phase) + 0.08 * rng.standard_normal(length)
    else:
        raise ValueError(f"Unknown synthetic noise kind: {kind}")
    x = x.astype(np.float32)
    r = rms(x)
    if r > 1e-8:
        x /= r
    return x
