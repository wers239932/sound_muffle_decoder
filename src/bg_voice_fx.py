"""Physically motivated acoustic simulators for distant & loudspeaker/PA background voices."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .audio_utils import SR, rms


def _make_synthetic_rir(
    rng: np.random.Generator,
    rt60: float,
    drr_db: float,
    sr: int = SR,
    pre_delay_ms: float = 0.0,
    slapback_ms: float | None = None,
    slapback_gain: float = 0.0,
    dark_cutoff_hz: float | None = None,
) -> np.ndarray:
    """Create a realistic synthetic Room/Hall Impulse Response (direct + early reflections + diffuse tail)."""
    ir_len = int(round(max(0.15, min(rt60 * 1.15, 1.5)) * sr))
    ir = np.zeros(ir_len, dtype=np.float32)

    # Direct arrival
    d_idx = min(ir_len - 1, int(round(pre_delay_ms * 1e-3 * sr)))
    ir[d_idx] = 1.0

    # Early reflections (6-14 discrete echoes between 8ms and 85ms)
    n_early = int(rng.integers(6, 15))
    early = np.zeros(ir_len, dtype=np.float32)
    for _ in range(n_early):
        t_ms = rng.uniform(8.0, 85.0)
        idx = d_idx + int(round(t_ms * 1e-3 * sr))
        if 0 <= idx < ir_len:
            amp = rng.uniform(0.15, 0.55) * np.exp(-3.0 * t_ms / max(rt60 * 1000.0, 100.0))
            sign = 1.0 if rng.random() > 0.5 else -1.0
            early[idx] += float(sign * amp)

    # Optional PA / station slapback echo
    if slapback_ms is not None and slapback_gain > 0.0:
        sb_idx = d_idx + int(round(slapback_ms * 1e-3 * sr))
        if sb_idx < ir_len:
            early[sb_idx] += float(slapback_gain)
        sb2 = d_idx + int(round(slapback_ms * 2.0 * 1e-3 * sr))
        if sb2 < ir_len:
            early[sb2] += float(slapback_gain * 0.45)

    # Diffuse late reverberation (shaped Gaussian noise with exponential decay)
    t = np.arange(ir_len, dtype=np.float32) / sr
    decay_rate = 6.9078 / max(rt60, 0.08)  # -60 dB at t = rt60
    tail = np.zeros(ir_len, dtype=np.float32)
    tail_start = min(ir_len, d_idx + int(round(0.012 * sr)))
    if tail_start < ir_len:
        env = np.exp(-decay_rate * (t[tail_start:] - t[tail_start]))
        # Smooth build-up over first 15ms
        ramp_n = min(len(env), int(round(0.015 * sr)))
        env[:ramp_n] *= np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
        tail[tail_start:] = rng.standard_normal(len(env)).astype(np.float32) * env

    rev = early + tail
    if dark_cutoff_hz is not None:
        sos = signal.butter(2, min(dark_cutoff_hz / (sr / 2), 0.95), btype="low", output="sos")
        rev = signal.sosfilt(sos, rev).astype(np.float32)

    # Match exact DRR (Direct-to-Reverberant Ratio in dB)
    r_pow = float(np.sum(rev ** 2))
    if r_pow > 1e-12:
        desired_r_pow = 1.0 / (10.0 ** (drr_db / 10.0))
        rev *= float(np.sqrt(desired_r_pow / r_pow))

    ir = ir + rev
    norm = float(np.sqrt(np.sum(ir ** 2)))
    if norm > 1e-8:
        ir /= norm
    return ir.astype(np.float32)


def _soft_compress(x: np.ndarray, thresh: float = 0.25, ratio: float = 4.0) -> np.ndarray:
    """Simple static soft-knee dynamic range compressor."""
    mag = np.abs(x)
    over = np.maximum(mag - thresh, 0.0)
    comp_mag = np.where(mag > thresh, thresh + over / ratio, mag)
    scale = comp_mag / np.maximum(mag, 1e-8)
    return (x * scale).astype(np.float32)


def apply_distant_voice(
    x: np.ndarray,
    rng: np.random.Generator,
    sr: int = SR,
    out_len: int | None = None,
) -> np.ndarray:
    """Simulate someone talking far away across a room, corridor, or outdoor wall.

    If `out_len` is provided and `len(x) > out_len`, convolves the full padded input
    and slices the trailing `out_len` samples so reverberation is steady-state from sample 0
    (no artificial dry cold-start transient).
    """
    x = np.asarray(x, dtype=np.float32)
    r0 = rms(x)
    if r0 > 1e-8:
        x = x / r0

    # Air absorption / distance damping (roll off highs + slight low-mud reduction)
    lp_hz = float(rng.uniform(1600.0, 3800.0))
    hp_hz = float(rng.uniform(90.0, 220.0))
    sos_bp = signal.butter(3, [hp_hz / (sr / 2), min(lp_hz / (sr / 2), 0.92)], btype="band", output="sos")
    xf = signal.sosfilt(sos_bp, x).astype(np.float32)

    # Distance reverb: RT60 0.35-1.10s, DRR negative (-9 to -1 dB -> far-field dominates!)
    rt60 = float(rng.uniform(0.35, 1.10))
    drr_db = float(rng.uniform(-9.0, -1.0))
    rir = _make_synthetic_rir(
        rng, rt60=rt60, drr_db=drr_db, sr=sr,
        dark_cutoff_hz=float(rng.uniform(2200.0, 4200.0)),
    )
    full = signal.fftconvolve(xf, rir, mode="full")[: len(x)].astype(np.float32)
    if out_len is not None and len(full) >= out_len:
        start = len(full) - out_len
        y = full[start : start + out_len].copy()
    else:
        y = full
    r1 = rms(y)
    if r1 > 1e-8:
        y /= r1
    return y


def apply_loudspeaker_voice(
    x: np.ndarray,
    rng: np.random.Generator,
    sr: int = SR,
    out_len: int | None = None,
) -> np.ndarray:
    """Simulate a PA system, megaphone, intercom, radio, or TV speaker in the background.

    If `out_len` is provided and `len(x) > out_len`, slices the trailing `out_len` samples
    after reverb convolution so echoes/reverb are already steady-state at sample 0.
    """
    x = np.asarray(x, dtype=np.float32)
    r0 = rms(x)
    if r0 > 1e-8:
        x = x / r0

    # 1. Dynamic compression (PA/radio announcers are heavily compressed)
    xc = _soft_compress(x * 0.4, thresh=0.18, ratio=float(rng.uniform(3.5, 6.0)))
    r_c = rms(xc)
    if r_c > 1e-8:
        xc /= r_c

    # 2. Horn / small-speaker bandpass (320-600 Hz HP, 2500-4000 Hz LP)
    hp_hz = float(rng.uniform(300.0, 620.0))
    lp_hz = float(rng.uniform(2400.0, 4000.0))
    sos = signal.butter(4, [hp_hz / (sr / 2), min(lp_hz / (sr / 2), 0.92)], btype="band", output="sos")
    xf = signal.sosfilt(sos, xc).astype(np.float32)

    # 3. Nasal horn resonance boost around 1.1-2.2 kHz
    f_res = float(rng.uniform(1100.0, 2200.0))
    q = float(rng.uniform(1.8, 4.0))
    b_p, a_p = signal.iirpeak(f_res / (sr / 2), q)
    xf = xf + float(rng.uniform(0.35, 0.95)) * signal.lfilter(b_p, a_p, xf).astype(np.float32)

    # 4. Soft cone/amp saturation (harmonic distortion!)
    drive = float(rng.uniform(1.5, 3.8))
    r_f = rms(xf)
    if r_f > 1e-8:
        xf /= r_f
    xs = np.tanh(drive * 0.45 * xf).astype(np.float32)

    # 5. Subtle PA hum / hiss floor
    if rng.random() < 0.65:
        xs = xs + float(rng.uniform(0.015, 0.05)) * rng.standard_normal(len(xs)).astype(np.float32)

    # 6. Hall / station echo + reverb tail (optional stronger echo like a train station / outdoor PA!)
    rt60 = float(rng.uniform(0.45, 1.35))
    drr_db = float(rng.uniform(-6.0, 2.0))
    slap_ms = float(rng.uniform(75.0, 210.0)) if rng.random() < 0.75 else None
    slap_g = float(rng.uniform(0.25, 0.55)) if slap_ms is not None else 0.0
    rir = _make_synthetic_rir(
        rng, rt60=rt60, drr_db=drr_db, sr=sr,
        slapback_ms=slap_ms, slapback_gain=slap_g,
        dark_cutoff_hz=float(rng.uniform(2500.0, 4500.0)),
    )
    full = signal.fftconvolve(xs, rir, mode="full")[: len(x)].astype(np.float32)
    if out_len is not None and len(full) >= out_len:
        start = len(full) - out_len
        y = full[start : start + out_len].copy()
    else:
        y = full
    r1 = rms(y)
    if r1 > 1e-8:
        y /= r1
    return y


def apply_fg_room_reverb(
    x: np.ndarray,
    rng: np.random.Generator,
    sr: int = SR,
    out_len: int | None = None,
) -> np.ndarray:
    """Light realistic foreground microphone room reverb (RT60 0.15-0.45s, positive DRR +3..+12 dB)."""
    x = np.asarray(x, dtype=np.float32)
    rt60 = float(rng.uniform(0.15, 0.45))
    drr_db = float(rng.uniform(3.0, 12.0))
    rir = _make_synthetic_rir(
        rng, rt60=rt60, drr_db=drr_db, sr=sr,
        dark_cutoff_hz=float(rng.uniform(4200.0, 7200.0)),
    )
    full = signal.fftconvolve(x, rir, mode="full")[: len(x)].astype(np.float32)
    if out_len is not None and len(full) >= out_len:
        start = len(full) - out_len
        y = full[start : start + out_len].copy()
    else:
        y = full
    r0 = rms(x[len(x) - out_len :] if out_len is not None and len(x) >= out_len else x)
    r1 = rms(y)
    if r1 > 1e-8 and r0 > 1e-8:
        y = y * (r0 / r1)
    return y
