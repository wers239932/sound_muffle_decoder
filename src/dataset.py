"""Dataset loader and reproducible mixture generator for noise-recovery experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .audio_utils import (
    SR,
    align_length,
    frame_vad,
    generate_synthetic_noise,
    mix_at_active_snr,
    resample_exact,
    rms,
)
from .bg_voice_fx import apply_distant_voice, apply_loudspeaker_voice

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "cache" / "manifest.json"

SYNTH_STAT_KINDS = ["white", "pink", "brown", "fan"]
SYNTH_TONAL_KINDS = ["hum", "narrowband_sweep"]


def load_manifest() -> dict[str, Any]:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def read_audio_16k(path: str, target_sr: int = SR) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != target_sr:
        x = resample_exact(x, sr, target_sr)
    return x.astype(np.float32)


def crop_or_loop(x: np.ndarray, length: int, rng: np.random.Generator, loop: bool = True) -> np.ndarray:
    if len(x) == length:
        return x.copy()
    if len(x) > length:
        start = int(rng.integers(0, len(x) - length + 1))
        return x[start : start + length].copy()
    if loop:
        reps = int(np.ceil(length / max(len(x), 1)))
        tiled = np.tile(x, reps)
        start = int(rng.integers(0, len(tiled) - length + 1))
        return tiled[start : start + length].copy()
    pad = length - len(x)
    left = int(rng.integers(0, pad + 1))
    return np.pad(x, (left, pad - left)).astype(np.float32)


def make_speech_clip(
    speech_pool: list[dict[str, str]],
    length: int,
    rng: np.random.Generator,
    mode: str = "natural",
) -> tuple[np.ndarray, str]:
    """Sample a speech clip with controlled speech activity mode.

    modes:
      - natural: random crop (concatenate utterances if short, preserving natural pauses)
      - continuous: strip long silences so speech covers ~90%+ of clip
      - sparse: active speech for ~35-45% of clip surrounded by silence
      - silence: pure zero speech (for testing user's no-speech hypothesis!)
    """
    if mode == "silence":
        return np.zeros(length, dtype=np.float32), "none"

    item = speech_pool[int(rng.integers(0, len(speech_pool)))]
    spk = item["speaker"]
    x = read_audio_16k(item["path"])
    if len(x) < length and mode != "sparse":
        # Concatenate another utterance from same speaker if available, or pad gently
        same = [it for it in speech_pool if it["speaker"] == spk and it["path"] != item["path"]]
        pieces = [x]
        cur_len = len(x)
        while cur_len < length and same:
            it2 = same[int(rng.integers(0, len(same)))]
            x2 = read_audio_16k(it2["path"])
            gap = np.zeros(int(rng.uniform(0.15, 0.5) * SR), dtype=np.float32)
            pieces.extend([gap, x2])
            cur_len += len(gap) + len(x2)
        x = np.concatenate(pieces)

    if mode == "natural":
        s = crop_or_loop(x, length, rng, loop=True)
    elif mode == "continuous":
        vad = frame_vad(x, frame_len=512, hop_len=128, rel_thresh_db=-26.0)
        # Keep only active frames
        keep = []
        for i, v in enumerate(vad):
            if v:
                st = max(0, i * 128 - 64)
                en = min(len(x), st + 128)
                keep.append(x[st:en])
        if keep:
            xc = np.concatenate(keep)
            s = crop_or_loop(xc, length, rng, loop=True)
        else:
            s = crop_or_loop(x, length, rng, loop=True)
    elif mode == "sparse":
        # Place ~1.2s of active speech inside a `length`-sample clip (e.g. 3s -> ~40% speech)
        vad = frame_vad(x, frame_len=512, hop_len=128, rel_thresh_db=-26.0)
        active_idx = np.where(vad)[0]
        if len(active_idx) > 20:
            st = int(active_idx[0] * 128)
            en = int(min(len(x), active_idx[-1] * 128))
            seg_all = x[st:en]
        else:
            seg_all = x
        burst_len = int(round(length * rng.uniform(0.30, 0.42)))
        burst = crop_or_loop(seg_all, burst_len, rng, loop=True)
        # Smooth edges 10ms
        fade = min(160, len(burst) // 4)
        burst[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        burst[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        s = np.zeros(length, dtype=np.float32)
        offset = int(rng.integers(int(0.1 * length), max(int(0.1 * length) + 1, length - burst_len - int(0.1 * length))))
        s[offset : offset + burst_len] = burst
    elif mode == "half_split":
        # First half silence (noise only), second half continuous speech (clean direct A/B!)
        half = length // 2
        vad = frame_vad(x, frame_len=512, hop_len=128, rel_thresh_db=-26.0)
        keep = [x[i * 128 : min(len(x), (i + 1) * 128)] for i, v in enumerate(vad) if v]
        xc = np.concatenate(keep) if keep else x
        seg = crop_or_loop(xc, length - half, rng, loop=True)
        s = np.zeros(length, dtype=np.float32)
        s[half:] = seg
    else:
        raise ValueError(f"Unknown speech mode: {mode}")

    return align_length(s, length), spk


def make_noise_clip(
    noise_pool: list[dict[str, Any]],
    speech_pool: list[dict[str, str]],
    target_speaker: str,
    length: int,
    rng: np.random.Generator,
    force_class: str | None = None,
    noise_class_list: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample a noise waveform and metadata dict."""
    if noise_class_list is None:
        noise_class_list = [
            "clean",
            "synthetic_stat",
            "synthetic_tonal",
            "env_broadband",
            "urban_motor",
            "alarm_tonal",
            "transient_impulse",
            "animal",
            "human_nonverbal",
            "babble",
        ]
    cls = force_class if force_class is not None else str(rng.choice(noise_class_list))

    if cls == "clean":
        return np.zeros(length, dtype=np.float32), {
            "class": "clean",
            "category": "clean",
            "stationary": True,
            "source": "none",
        }

    if cls == "synthetic_stat":
        kind = str(rng.choice(SYNTH_STAT_KINDS))
        n = generate_synthetic_noise(kind, length, rng, SR)
        return n, {
            "class": "synthetic_stat",
            "category": kind,
            "stationary": True,
            "source": "synthetic",
        }

    if cls == "synthetic_tonal":
        kind = str(rng.choice(SYNTH_TONAL_KINDS))
        n = generate_synthetic_noise(kind, length, rng, SR)
        return n, {
            "class": "synthetic_tonal",
            "category": kind,
            "stationary": (kind == "hum"),
            "source": "synthetic",
        }

    if cls == "babble":
        # Sum 2 or 3 other speakers from same split (never target speaker!)
        other = [it for it in speech_pool if it["speaker"] != target_speaker]
        k = int(rng.integers(2, 4))
        picked_spks = set()
        mix = np.zeros(length, dtype=np.float32)
        for _ in range(k):
            cand = [it for it in other if it["speaker"] not in picked_spks]
            if not cand:
                cand = other
            it = cand[int(rng.integers(0, len(cand)))]
            picked_spks.add(it["speaker"])
            w = read_audio_16k(it["path"])
            w = crop_or_loop(w, length, rng, loop=True)
            r = rms(w)
            if r > 1e-8:
                w = w / r
            mix += w * float(rng.uniform(0.7, 1.3))
        r = rms(mix)
        if r > 1e-8:
            mix /= r
        return mix.astype(np.float32), {
            "class": "babble",
            "category": f"babble_{k}spk",
            "stationary": False,
            "source": "librispeech",
        }

    if cls == "single_bg_speaker":
        other = [it for it in speech_pool if it["speaker"] != target_speaker]
        it = other[int(rng.integers(0, len(other)))]
        w = read_audio_16k(it["path"])
        w = crop_or_loop(w, length, rng, loop=True)
        r = rms(w)
        if r > 1e-8:
            w /= r
        return w.astype(np.float32), {
            "class": "single_bg_speaker",
            "category": "single_bg_speaker",
            "stationary": False,
            "source": "librispeech",
        }

    if cls == "distant_voice":
        other = [it for it in speech_pool if it["speaker"] != target_speaker]
        it = other[int(rng.integers(0, len(other)))]
        w = read_audio_16k(it["path"])
        # Pre-roll 1.5s (> max RT60=1.10s) so reverberation is steady-state from sample 0
        pre_pad = int(round(1.5 * SR))
        w = crop_or_loop(w, length + pre_pad, rng, loop=True)
        w = apply_distant_voice(w, rng, SR, out_len=length)
        return w.astype(np.float32), {
            "class": "distant_voice",
            "category": "distant_voice",
            "stationary": False,
            "source": "librispeech+rir",
        }

    if cls == "loudspeaker_voice":
        other = [it for it in speech_pool if it["speaker"] != target_speaker]
        it = other[int(rng.integers(0, len(other)))]
        w = read_audio_16k(it["path"])
        # Pre-roll 1.5s (> max RT60=1.35s) so PA echoes/reverb are steady-state from sample 0
        pre_pad = int(round(1.5 * SR))
        w = crop_or_loop(w, length + pre_pad, rng, loop=True)
        w = apply_loudspeaker_voice(w, rng, SR, out_len=length)
        return w.astype(np.float32), {
            "class": "loudspeaker_voice",
            "category": "loudspeaker_voice",
            "stationary": False,
            "source": "librispeech+pa_fx",
        }

    # ESC-50 group
    cands = [it for it in noise_pool if it["group"] == cls]
    if not cands:
        raise ValueError(f"No noise items found for group: {cls}")
    it = cands[int(rng.integers(0, len(cands)))]
    w = read_audio_16k(it["path"])
    # Avoid grabbing an entirely silent slice of an ESC-50 transient clip
    best = None
    best_r = -1.0
    for _ in range(5):
        cand_w = crop_or_loop(w, length, rng, loop=True)
        cr = rms(cand_w)
        if cr > best_r:
            best_r = cr
            best = cand_w
        if cr > 0.01:
            break
    n = best if best is not None else np.zeros(length, dtype=np.float32)
    r = rms(n)
    if r > 1e-8:
        n /= r
    return n.astype(np.float32), {
        "class": cls,
        "category": it["category"],
        "stationary": bool(it["stationary"]),
        "source": "esc50",
    }


def make_mixture(
    manifest: dict[str, Any],
    split: str,
    length: int,
    snr_db: float,
    rng: np.random.Generator,
    speech_mode: str = "natural",
    force_class: str | None = None,
    noise_class_list: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a single (noisy, speech, noise, meta) mixture."""
    sp_pool = manifest["speech"][split]
    nz_pool = manifest["noise"][split]
    s, spk = make_speech_clip(sp_pool, length, rng, mode=speech_mode)
    n, meta = make_noise_clip(
        nz_pool, sp_pool, spk, length, rng,
        force_class=force_class,
        noise_class_list=noise_class_list,
    )
    if meta["class"] == "clean":
        # Normalize speech only
        act = frame_vad(s, frame_len=400, hop_len=128)
        s_act = s[np.repeat(act, 128)[: len(s)]] if act.any() else s
        r = rms(s_act)
        if r > 1e-8:
            s = s * (0.1 / r)
        peak = float(np.max(np.abs(s)))
        if peak > 0.99:
            s *= 0.99 / peak
        y = s.copy()
        n = np.zeros_like(s)
    elif speech_mode == "silence":
        # Pure noise at target RMS corresponding to snr_db relative to 0.1
        n_rms = rms(n)
        desired = 0.1 / (10.0 ** (snr_db / 20.0))
        if n_rms > 1e-8:
            n = n * (desired / n_rms)
        peak = float(np.max(np.abs(n)))
        if peak > 0.99:
            n *= 0.99 / peak
        y = n.copy()
        s = np.zeros_like(n)
    else:
        y, s, n = mix_at_active_snr(s, n, snr_db=snr_db, target_active_rms=0.1)

    meta["snr_db"] = float(snr_db)
    meta["speaker"] = spk
    meta["speech_mode"] = speech_mode
    meta["speech_coverage"] = float(np.mean(frame_vad(s))) if speech_mode != "silence" else 0.0
    return {"noisy": y, "speech": s, "noise": n, "meta": meta}
