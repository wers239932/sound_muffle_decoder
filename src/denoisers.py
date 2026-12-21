"""Unified denoiser suite: classical DSP + neural denoisers at 16 kHz.

All denoisers accept a 1D float32 waveform `noisy` (at 16 kHz) and return a
1D float32 waveform of the exact same length (latency-compensated when needed).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.special import exp1

from .audio_utils import (
    HOP_LENGTH,
    N_FFT,
    SR,
    WIN_LENGTH,
    align_length,
    align_waveform_by_lag,
    istft_np,
    resample_exact,
    stft_np,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "models"


def _estimate_noise_mag_blind(mag: np.ndarray, quantile: float = 0.20) -> np.ndarray:
    """Blind noise magnitude estimate from lowest-energy frames (stationary assumption)."""
    frame_e = np.mean(mag ** 2, axis=0)
    k = max(3, int(round(len(frame_e) * quantile)))
    idx = np.argsort(frame_e)[:k]
    return np.mean(mag[:, idx], axis=1, keepdims=True).astype(np.float32)


def _track_noise_psd_mcra(power: np.ndarray, alpha_d: float = 0.90) -> np.ndarray:
    """Simplified Minimum Statistics / MCRA-like recursive noise PSD tracker."""
    F, T = power.shape
    noise_psd = np.zeros_like(power, dtype=np.float64)
    # Smooth power over time & frequency
    alpha_s = 0.85
    S = np.zeros_like(power, dtype=np.float64)
    S[:, 0] = power[:, 0]
    for t in range(1, T):
        # 3-bin freq smoothing
        p = power[:, t]
        pf = 0.25 * np.roll(p, -1) + 0.5 * p + 0.25 * np.roll(p, 1)
        pf[0] = 0.75 * p[0] + 0.25 * p[1]
        pf[-1] = 0.75 * p[-1] + 0.25 * p[-2]
        S[:, t] = alpha_s * S[:, t - 1] + (1.0 - alpha_s) * pf

    # Initialize from quietest 15% of frames
    frame_e = np.mean(power, axis=0)
    k = max(3, int(round(T * 0.15)))
    n_est = np.mean(power[:, np.argsort(frame_e)[:k]], axis=1).astype(np.float64)
    n_est = np.maximum(n_est, 1e-12)
    S_min = S[:, 0].copy()
    S_min = np.maximum(S_min, 1e-12)

    win_len = 60  # ~0.48s sliding minimum window
    for t in range(T):
        lo = max(0, t - win_len + 1)
        S_min = np.min(S[:, lo : t + 1], axis=1)
        ratio = S[:, t] / np.maximum(S_min, 1e-12)
        # Speech presence probability heuristic
        p_speech = np.clip((ratio - 2.0) / 4.0, 0.0, 1.0)
        alpha_eff = alpha_d + (1.0 - alpha_d) * p_speech
        n_est = alpha_eff * n_est + (1.0 - alpha_eff) * power[:, t]
        noise_psd[:, t] = np.maximum(n_est, 1e-12)
    return noise_psd.astype(np.float32)


def spectral_subtraction(
    noisy: np.ndarray,
    sr: int = SR,
    alpha: float = 1.8,
    beta: float = 0.05,
    oracle_noise: np.ndarray | None = None,
    phase_mode: str = "keep",
    rng_seed: int = 0,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    smooth_gain: bool = True,
) -> np.ndarray:
    """Berouti spectral subtraction (keeps noisy phase by default)."""
    spec = stft_np(noisy, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    mag = np.abs(spec)
    phase = np.angle(spec)
    if oracle_noise is not None:
        n_spec = stft_np(oracle_noise, n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        n_mag = np.sqrt(np.mean(np.abs(n_spec) ** 2, axis=1, keepdims=True)).astype(np.float32)
    else:
        n_mag = _estimate_noise_mag_blind(mag, quantile=0.20)

    out_mag = mag - alpha * n_mag
    floor = beta * n_mag if beta > 0.0 else 0.0
    out_mag = np.maximum(out_mag, floor)

    if smooth_gain and beta > 0.0:
        gain = out_mag / np.maximum(mag, 1e-8)
        gain = np.clip(gain, 0.0, 1.0)
        # Light 3-frame temporal smoothing (typical real denoiser)
        g_sm = gain.copy()
        if gain.shape[1] >= 3:
            g_sm[:, 1:-1] = 0.2 * gain[:, :-2] + 0.6 * gain[:, 1:-1] + 0.2 * gain[:, 2:]
        out_mag = mag * g_sm

    if phase_mode == "keep":
        out_spec = out_mag * np.exp(1j * phase)
    elif phase_mode == "random":
        rng = np.random.default_rng(rng_seed)
        rand_p = rng.uniform(-np.pi, np.pi, size=phase.shape).astype(np.float32)
        out_spec = out_mag * np.exp(1j * rand_p)
    elif phase_mode == "zero":
        out_spec = out_mag.astype(np.complex64)
    else:
        raise ValueError(f"Unknown phase_mode: {phase_mode}")

    return align_length(
        istft_np(out_spec, length=len(noisy), n_fft=n_fft, hop_length=hop_length, win_length=win_length),
        len(noisy),
    )


def wiener_dd(
    noisy: np.ndarray,
    sr: int = SR,
    alpha_dd: float = 0.96,
    g_min: float = 0.02,
    phase_mode: str = "keep",
    rng_seed: int = 0,
) -> np.ndarray:
    """Decision-directed Wiener filter with MCRA-like blind noise PSD tracker."""
    spec = stft_np(noisy, N_FFT, HOP_LENGTH, WIN_LENGTH)
    mag = np.abs(spec).astype(np.float64)
    power = mag ** 2
    phase = np.angle(spec)
    noise_psd = _track_noise_psd_mcra(power).astype(np.float64)

    F, T = power.shape
    gain = np.ones((F, T), dtype=np.float64)
    prev_clean_pow = np.zeros(F, dtype=np.float64)
    for t in range(T):
        gamma = power[:, t] / np.maximum(noise_psd[:, t], 1e-12)
        gamma = np.clip(gamma, 0.0, 1e6)
        xi_ml = np.maximum(gamma - 1.0, 0.0)
        if t == 0:
            xi = xi_ml
        else:
            xi = alpha_dd * (prev_clean_pow / np.maximum(noise_psd[:, t], 1e-12)) + (1.0 - alpha_dd) * xi_ml
        xi = np.maximum(xi, 1e-6)
        g = xi / (1.0 + xi)
        g = np.clip(g, g_min, 1.0)
        gain[:, t] = g
        prev_clean_pow = (g * mag[:, t]) ** 2

    out_mag = (mag * gain).astype(np.float32)
    if phase_mode == "keep":
        out_spec = out_mag * np.exp(1j * phase)
    elif phase_mode == "random":
        rng = np.random.default_rng(rng_seed)
        out_spec = out_mag * np.exp(1j * rng.uniform(-np.pi, np.pi, size=phase.shape))
    else:
        raise ValueError(f"Unknown phase_mode: {phase_mode}")

    return align_length(istft_np(out_spec, length=len(noisy)), len(noisy))


def mmse_lsa(
    noisy: np.ndarray,
    sr: int = SR,
    alpha_dd: float = 0.96,
    g_min: float = 0.02,
) -> np.ndarray:
    """Ephraim-Malah MMSE Log-Spectral Amplitude estimator."""
    spec = stft_np(noisy, N_FFT, HOP_LENGTH, WIN_LENGTH)
    mag = np.abs(spec).astype(np.float64)
    power = mag ** 2
    phase = np.angle(spec)
    noise_psd = _track_noise_psd_mcra(power).astype(np.float64)

    F, T = power.shape
    gain = np.ones((F, T), dtype=np.float64)
    prev_clean_pow = np.zeros(F, dtype=np.float64)
    for t in range(T):
        gamma = np.clip(power[:, t] / np.maximum(noise_psd[:, t], 1e-12), 1e-6, 1e5)
        xi_ml = np.maximum(gamma - 1.0, 0.0)
        if t == 0:
            xi = np.maximum(xi_ml, 1e-6)
        else:
            xi = np.maximum(
                alpha_dd * (prev_clean_pow / np.maximum(noise_psd[:, t], 1e-12))
                + (1.0 - alpha_dd) * xi_ml,
                1e-6,
            )
        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-8, 500.0)
        g = (xi / (1.0 + xi)) * np.exp(0.5 * exp1(v))
        g = np.clip(np.nan_to_num(g, nan=g_min, posinf=1.0, neginf=g_min), g_min, 1.0)
        gain[:, t] = g
        prev_clean_pow = (g * mag[:, t]) ** 2

    out_spec = (mag * gain).astype(np.float32) * np.exp(1j * phase)
    return align_length(istft_np(out_spec, length=len(noisy)), len(noisy))


def noisereduce_apply(
    noisy: np.ndarray,
    sr: int = SR,
    stationary: bool = True,
    prop_decrease: float = 0.90,
) -> np.ndarray:
    """Wrapper around `noisereduce` spectral gating."""
    import noisereduce as nr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = nr.reduce_noise(
            y=noisy.astype(np.float32),
            sr=sr,
            stationary=stationary,
            prop_decrease=prop_decrease,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            use_tqdm=False,
        )
    y = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return align_length(y, len(noisy))


# --- Neural Denoisers (lazy-loaded singletons) ---

_NSNET2_CACHE: dict[str, object] = {}


def _load_nsnet2_16k():
    if "sess" in _NSNET2_CACHE:
        return _NSNET2_CACHE["sess"]
    import onnxruntime as ort

    p16 = MODELS_DIR / "nsnet2-20ms-baseline.onnx"
    p48 = MODELS_DIR / "nsnet2-20ms-48k-baseline.onnx"
    if p16.exists() and p16.stat().st_size > 100_000:
        path, work_sr = p16, 16000
    elif p48.exists() and p48.stat().st_size > 100_000:
        path, work_sr = p48, 48000
    else:
        return None
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    _NSNET2_CACHE["sess"] = (sess, work_sr)
    return _NSNET2_CACHE["sess"]


def nsnet2_apply(noisy: np.ndarray, sr: int = SR, mingain_db: float = -80.0) -> np.ndarray:
    """Microsoft DNS Challenge NSNet2 ONNX mask denoiser (keeps noisy phase)."""
    loaded = _load_nsnet2_16k()
    if loaded is None:
        raise RuntimeError("NSNet2 ONNX model not found in data/models/")
    sess, work_sr = loaded
    x = resample_exact(noisy, sr, work_sr) if sr != work_sr else noisy.astype(np.float32)

    # NSNet2 uses 20ms window, 10ms hop, sqrt-Hann analysis/synthesis
    win_len = int(round(0.020 * work_sr))
    hop_len = int(round(0.010 * work_sr))
    n_fft = win_len  # 320 for 16k, 960 for 48k -> 161 or 481 bins
    win = np.sqrt(np.hanning(win_len + 1)[:-1]).astype(np.float32)

    pad = win_len - hop_len
    x_pad = np.pad(x, (pad, pad), mode="constant")
    n_frames = 1 + (len(x_pad) - win_len) // hop_len
    frames = np.stack([x_pad[i * hop_len : i * hop_len + win_len] * win for i in range(n_frames)], axis=0)
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)  # (T, F)
    mag_sq = np.abs(spec) ** 2
    log_pow = np.log10(np.maximum(mag_sq, 1e-12)).astype(np.float32)

    inp_name = sess.get_inputs()[0].name
    gain = sess.run(None, {inp_name: log_pow[None, :, :]})[0][0]  # (T, F)
    min_g = 10.0 ** (mingain_db / 20.0)
    gain = np.clip(gain, min_g, 1.0)
    out_spec = spec * gain
    out_frames = np.fft.irfft(out_spec, n=n_fft, axis=-1) * win[None, :]
    out = np.zeros(len(x_pad), dtype=np.float64)
    wsum = np.zeros(len(x_pad), dtype=np.float64)
    w2 = win.astype(np.float64) ** 2
    for i in range(n_frames):
        s = i * hop_len
        out[s : s + win_len] += out_frames[i]
        wsum[s : s + win_len] += w2
    mask = wsum > 1e-8
    out[mask] /= wsum[mask]
    out = out[pad : pad + len(x)].astype(np.float32)
    if sr != work_sr:
        out = resample_exact(out, work_sr, sr)
    return align_length(out, len(noisy))


_RNNOISE_AVAILABLE: bool | None = None


def rnnoise_available() -> bool:
    global _RNNOISE_AVAILABLE
    if _RNNOISE_AVAILABLE is not None:
        return _RNNOISE_AVAILABLE
    try:
        import pyrnnoise  # noqa: F401
        _RNNOISE_AVAILABLE = True
    except Exception:
        _RNNOISE_AVAILABLE = False
    return _RNNOISE_AVAILABLE


def rnnoise_apply(noisy: np.ndarray, sr: int = SR) -> np.ndarray:
    """RNNoise neural denoiser (48 kHz Bark-band GRU, via pyrnnoise)."""
    from pyrnnoise import RNNoise

    x48 = resample_exact(noisy, sr, 48000)
    x_int16 = np.clip(x48 * 32767.0, -32768.0, 32767.0).astype(np.int16)
    denoiser = RNNoise(sample_rate=48000)
    chunks = []
    # pyrnnoise.denoise_chunk yields (speech_prob, denoised_frame)
    for _, frame in denoiser.denoise_chunk(x_int16, partial=True):
        chunks.append(np.asarray(frame).reshape(-1))
    y48 = np.concatenate(chunks).astype(np.float32) / 32767.0
    y16 = resample_exact(y48, 48000, sr)
    y16 = align_length(y16, len(noisy))
    y16, _ = align_waveform_by_lag(y16, noisy, max_lag=640)
    return y16.astype(np.float32)


_DF_CACHE: dict[str, object] = {}


def _load_df_slim_lib():
    if "slim_lib" in _DF_CACHE:
        return _DF_CACHE["slim_lib"]
    try:
        import ctypes
        import deepfilternet_slim as dfs

        lib = dfs.load_library()
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        lib.df_create.restype = ctypes.c_void_p
        lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.df_get_frame_length.restype = ctypes.c_size_t
        lib.df_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.df_process_frame.restype = ctypes.c_float
        lib.df_free.argtypes = [ctypes.c_void_p]
        model_p = str(dfs.model_path()).encode("utf-8")
        _DF_CACHE["slim_lib"] = (lib, model_p)
        return _DF_CACHE["slim_lib"]
    except Exception:
        return None


def _load_df():
    if "df" in _DF_CACHE:
        return _DF_CACHE["df"]
    slim = _load_df_slim_lib()
    if slim is not None:
        _DF_CACHE["df"] = ("slim", slim)
        return _DF_CACHE["df"]
    try:
        from df.enhance import init_df
        model, df_state, _ = init_df(log_level="ERROR")
        _DF_CACHE["df"] = ("py", (model, df_state))
        return _DF_CACHE["df"]
    except Exception:
        return None


def deepfilternet_available() -> bool:
    return _load_df() is not None


def deepfilternet_apply(noisy: np.ndarray, sr: int = SR, atten_lim_db: float = 100.0) -> np.ndarray:
    """DeepFilterNet3 48 kHz complex deep-filtering neural denoiser (exact latency alignment)."""
    loaded = _load_df()
    if loaded is None:
        raise RuntimeError("DeepFilterNet not installed")
    x48 = resample_exact(noisy, sr, 48000).astype(np.float32)

    if loaded[0] == "slim":
        import ctypes

        lib, model_p = loaded[1]
        st = lib.df_create(model_p, float(atten_lim_db), None)
        try:
            flen = int(lib.df_get_frame_length(st))
            # Pad tail by 2 frames so latency-shifted output isn't clipped at the end
            orig_len = len(x48)
            pad_extra = flen * 3
            n_frames = int(np.ceil((orig_len + pad_extra) / flen))
            x_pad = np.pad(x48, (0, n_frames * flen - orig_len), mode="constant").astype(np.float32)
            out_buf = np.zeros_like(x_pad, dtype=np.float32)
            in_frame = np.zeros(flen, dtype=np.float32)
            out_frame = np.zeros(flen, dtype=np.float32)
            for i in range(n_frames):
                in_frame[:] = x_pad[i * flen : (i + 1) * flen]
                lib.df_process_frame(
                    st,
                    in_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                out_buf[i * flen : (i + 1) * flen] = out_frame
        finally:
            lib.df_free(st)
        # Align DF3 output (compensates its ~2-frame STFT lookahead delay)
        x48_pad = np.pad(x48, (0, len(out_buf) - len(x48)))
        _, lag = align_waveform_by_lag(out_buf, x48_pad, max_lag=flen * 4)
        if lag > 0:
            y48 = out_buf[lag : lag + orig_len]
        elif lag < 0:
            y48 = np.pad(out_buf, (-lag, 0))[:orig_len]
        else:
            y48 = out_buf[:orig_len]
        y48 = align_length(y48, orig_len)
    else:
        import torch
        from df.enhance import enhance

        model, df_state = loaded[1]
        with torch.no_grad():
            t = torch.from_numpy(x48).unsqueeze(0).float()
            y48 = enhance(model, df_state, t).squeeze(0).cpu().numpy().astype(np.float32)
    y16 = resample_exact(y48, 48000, sr)
    return align_length(y16, len(noisy))


_DNS64_CACHE: dict[str, object] = {}


def _load_dns64():
    if "model" in _DNS64_CACHE:
        return _DNS64_CACHE["model"]
    from denoiser import pretrained

    model = pretrained.dns64().cpu()
    model.eval()
    _DNS64_CACHE["model"] = model
    return model


def dns64_available() -> bool:
    try:
        import denoiser  # noqa: F401
        return True
    except Exception:
        return False


def dns64_apply(noisy: np.ndarray, sr: int = SR) -> np.ndarray:
    """Meta/Facebook Denoiser DNS64 (end-to-end time-domain Demucs waveform denoiser)."""
    import torch

    if sr != 16000:
        x = resample_exact(noisy, sr, 16000)
    else:
        x = noisy.astype(np.float32)
    model = _load_dns64()
    with torch.no_grad():
        t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).float()
        y = model(t).squeeze().cpu().numpy().astype(np.float32)
    if sr != 16000:
        y = resample_exact(y, 16000, sr)
    return align_length(y, len(noisy))


def get_available_denoisers() -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Return dict of all working denoisers available in this environment."""
    d: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "specsub_soft": lambda x: spectral_subtraction(x, SR, alpha=1.8, beta=0.05, smooth_gain=True),
        "specsub_hard": lambda x: spectral_subtraction(x, SR, alpha=1.8, beta=0.0, smooth_gain=False),
        "noisereduce_stat": lambda x: noisereduce_apply(x, SR, stationary=True, prop_decrease=0.90),
        "noisereduce_nonstat": lambda x: noisereduce_apply(x, SR, stationary=False, prop_decrease=0.90),
        "wiener_dd": lambda x: wiener_dd(x, SR, alpha_dd=0.96, g_min=0.02),
        "mmse_lsa": lambda x: mmse_lsa(x, SR, alpha_dd=0.96, g_min=0.02),
    }
    if _load_nsnet2_16k() is not None:
        d["nsnet2"] = lambda x: nsnet2_apply(x, SR)
    if rnnoise_available():
        d["rnnoise"] = lambda x: rnnoise_apply(x, SR)
    if dns64_available():
        d["dns64"] = lambda x: dns64_apply(x, SR)
    if deepfilternet_available():
        d["deepfilternet"] = lambda x: deepfilternet_apply(x, SR)
    return d


def apply_denoiser(name: str, noisy: np.ndarray, **kwargs) -> np.ndarray:
    """Dispatch denoiser by name."""
    if name == "specsub_soft":
        return spectral_subtraction(noisy, SR, alpha=1.8, beta=0.05, smooth_gain=True, **kwargs)
    if name == "specsub_hard":
        return spectral_subtraction(noisy, SR, alpha=1.8, beta=0.0, smooth_gain=False, **kwargs)
    if name == "specsub_phase_rand":
        return spectral_subtraction(noisy, SR, alpha=1.8, beta=0.05, smooth_gain=True, phase_mode="random", **kwargs)
    if name == "noisereduce_stat":
        return noisereduce_apply(noisy, SR, stationary=True, prop_decrease=kwargs.get("prop_decrease", 0.90))
    if name == "noisereduce_stat_100":
        return noisereduce_apply(noisy, SR, stationary=True, prop_decrease=1.0)
    if name == "noisereduce_nonstat":
        return noisereduce_apply(noisy, SR, stationary=False, prop_decrease=kwargs.get("prop_decrease", 0.90))
    if name == "wiener_dd":
        return wiener_dd(noisy, SR, **kwargs)
    if name == "mmse_lsa":
        return mmse_lsa(noisy, SR, **kwargs)
    if name == "nsnet2":
        return nsnet2_apply(noisy, SR, **kwargs)
    if name == "rnnoise":
        return rnnoise_apply(noisy, SR)
    if name == "dns64":
        return dns64_apply(noisy, SR)
    if name == "deepfilternet":
        return deepfilternet_apply(noisy, SR)
    raise ValueError(f"Unknown denoiser: {name}")
