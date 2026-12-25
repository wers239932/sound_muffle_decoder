"""Phase 18 block C1: paired weak-event scenes, template detector, FP budget.

Question: which real weak events survive the frozen systems (exp11c, env42@20,
c3w512@10, D1 45@41, C1 45@3, flux_switch) and how many false sounds they
create. Positive scenes add a 128 ms transient event (5 ms smooth edges, taken
around the active peak of a separate transient file) on top of a speech +
continuous-background mixture u = s + b with the primary speech 6 dB above the
background. Every quad (one background/speech combo) shares its files, the
anti-clipping scale k and the negative member y- = D(k*u); the four positives
y+ = D(k*(u+e)) cover both event positions (0.625 / 1.375 s) and both levels
(-12 / -20 dB vs the local background RMS in the event window).

Phase-18 rulings (diagnosed on the first build, see RUN_LOG_18.md block C1):
- Template validity: only broadband crops (<= 15% energy below 300 Hz, best of
  10 peak-centered crops per file, up to 8 files per ESC category) are usable.
  Low-frequency crops correlate with wind/sea backgrounds and voiced speech
  leakage at 0.4-0.84 and invalidated the FP calibration. Categories with no
  valid file (door_wood_knock, fireworks on val) are dropped with reasons;
  the source count per split is therefore dynamic (meta["n_src"]), not 64.
- Energy floor: correlation windows with RMS below -60 dBFS are prohibited
  ("запрет нулевой энергии"); near-silent leakage windows otherwise produce
  arbitrary normalized correlations.

Detection uses maxima of the positive normalized correlation with the centered
template (minimum correlation 0.15, peak distance >= 128 ms, one match within
+/-20 ms of the true start). Per system the correlation threshold is
calibrated on the train negatives (minimal threshold with <= 1 false event
per minute) and frozen to val. 900 extra negative 2 s mixtures per split
(half speech-only, half speech+background, each with one assigned absent
template) provide 30 minutes of search time.

Commands:
  python -m src.p18_events --build            # build both splits (+ verify)
  python -m src.p18_events --check            # re-verify stored cache
  python -m src.p18_events --run              # all systems: calibrate + val
  python -m src.p18_events --controls         # detector controls
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import fftconvolve

from .audio_utils import pearson_corr, rms
from .dataset import read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import ROOT
from .exp7_clean_noise import decomp_np
from .p17_scenes import Cycler, active_rms_rel, esc_pool, peak_crop, speech_pool

SR = 16000
LENGTH = 32000  # 2 s
EV_LEN = 2048  # 128 ms
EDGE = 80  # 5 ms smooth edges
POSITIONS = (10000, 22000)  # 0.625 s, 1.375 s
LEVELS = (-12.0, -20.0)
SPEECH_TO_BG_DB = 6.0
SEEDS = {"train": 1801, "val": 1802}
MAX_PER_CAT = 8  # max valid source files per ESC category per split
N_EXTRA_NEG = 900  # 450 speech-only + 450 speech+background
CLIP_PEAK = 0.99
MIN_CORR = 0.15
MIN_PEAK_DIST = 2048  # 128 ms
MATCH_TOL = 320  # +/-20 ms
FP_BUDGET_PER_MIN = 1.0
SPEECH_ACT_RMS = 0.1
MIN_BG_RMS = 1e-5
MIN_LOCAL_BG_RMS = 1e-5  # event window background must not be practically zero
# --- phase-18 rulings (see RUN_LOG_18.md, block C1 diagnosis) -----------------
# 1. "запрет нулевой энергии": windows with RMS below -60 dBFS are prohibited
#    from detection. Without a meaningful floor, near-silent speech-leakage
#    windows produce arbitrary normalized correlations (up to 0.43 measured).
ENERGY_FLOOR_RMS = 1e-3
# 2. Template validity: a usable event crop must keep at most 15% of its
#    energy below 300 Hz. Low-frequency crops (rumble swells of transient
#    files) correlate with wind/sea backgrounds and voiced speech leakage at
#    0.4-0.84, which forced FP thresholds (~0.47) far above the event
#    correlation (~0.24 at -12 dB) and invalidated the test.
TMPL_MAX_LOWFRAC = 0.15
TMPL_LOW_HZ = 300.0
CROP_TRIES = 10

CACHE = ROOT / "runs" / "specsub_soft" / "p18_events"
METRICS = ROOT / "results" / "metrics"
CKPT = ROOT / "results" / "checkpoints" / "exp11c_real_nonvoice_specsub_soft.pt"
D1_CK = CACHE.parent / "p17_env45c4" / "epoch_41.pt"
C1_CK = CACHE.parent / "p17_gate_c1_s45" / "epoch_3.pt"
ENV42_CK = CACHE.parent / "p15_env42" / "epoch_20.pt"
C3_CK = CACHE.parent / "p16_c3w512" / "epoch_10.pt"
SYSTEMS = ("exp11c", "env42@20", "c3w512@10", "D1", "C1", "flux_switch")


# ------------------------------------------------------------------ scene math


def rms0(x: np.ndarray) -> float:
    """Epsilon-free RMS in float64: audio_utils.rms adds 1e-12 to the mean
    square, which distorts level math for tiny events (~1e-5)."""
    return float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))


def smooth_edges(ev: np.ndarray, edge: int = EDGE) -> np.ndarray:
    """5 ms raised-cosine ramps on both ends of the event."""
    w = np.ones(len(ev), dtype=np.float64)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge))
    w[:edge] = ramp
    w[-edge:] = ramp[::-1]
    return (ev * w).astype(np.float32)


def lowfreq_frac(ev: np.ndarray, cut_hz: float = TMPL_LOW_HZ) -> float:
    """Fraction of a crop's spectral energy below `cut_hz`."""
    e = np.asarray(ev, dtype=np.float64)
    P = np.abs(np.fft.rfft(e)) ** 2
    f = np.fft.rfftfreq(len(e), 1.0 / SR)
    return float(np.sum(P[f < cut_hz]) / (np.sum(P) + 1e-20))


def valid_event_crop(z: np.ndarray, rng):
    """Best valid 128 ms crop of a source file: not practically silent
    (rms >= 1e-6) and broadband (<= TMPL_MAX_LOWFRAC energy below 300 Hz).
    Tries CROP_TRIES peak-centered crops; returns the most broadband usable
    one, or None."""
    best = None
    for _ in range(CROP_TRIES):
        ev = smooth_edges(peak_crop(z, EV_LEN, rng))
        r = rms(ev)
        if r < 1e-6:
            continue
        lf = lowfreq_frac(ev)
        if lf <= TMPL_MAX_LOWFRAC:
            return ev
        if best is None or lf < best[1]:
            best = (ev, lf)
    return None


def select_event_sources(split: str, rng):
    """Valid event sources for a split: per ESC category (shuffled), take up
    to MAX_PER_CAT files that yield a valid crop. Categories with no valid
    file are dropped with a recorded reason (door_wood_knock / fireworks are
    inherently low-frequency and spectrally overlap the ambient backgrounds).
    Returns (events[N,EV_LEN], src_files[N], reasons)."""
    pool = esc_pool(split, "transient")
    by_cat: dict[str, list[dict]] = {}
    for m in pool:
        by_cat.setdefault(m["category"], []).append(m)
    events, files, reasons = [], [], []
    for cat in sorted(by_cat):
        order = rng.permutation(len(by_cat[cat]))
        taken = 0
        for i in order:
            if taken >= MAX_PER_CAT:
                break
            m = by_cat[cat][i]
            z = read_audio_16k(str(m["path"]))
            if len(z) < EV_LEN:
                continue
            ev = valid_event_crop(z, rng)
            if ev is None:
                reasons.append(
                    f"{Path(m['path']).name} ({cat}): no valid crop in "
                    f"{CROP_TRIES} tries (silent or >{TMPL_MAX_LOWFRAC:.0%} "
                    f"energy below {TMPL_LOW_HZ:.0f} Hz)"
                )
                continue
            events.append(ev)
            files.append(m)
            taken += 1
        if taken == 0:
            reasons.append(f"category {cat}: no valid source files, dropped")
    return np.stack(events), files, reasons


def scale_speech_bg(s_raw: np.ndarray, b_raw: np.ndarray):
    """u = s + b with the primary speech SPEECH_TO_BG_DB above the background
    (overall RMS ratio on the 2 s window). Returns (s, b) scaled; the common
    anti-clipping scale is applied later."""
    s_act = active_rms_rel(s_raw)
    if s_act < 1e-6:
        raise ValueError("silent speech")
    s = s_raw * (SPEECH_ACT_RMS / s_act)
    b_act = active_rms_rel(b_raw)
    if b_act < 1e-6:
        raise ValueError("silent background")
    b = b_raw * (1.0 / b_act)
    b = b * (rms(s) / (10.0 ** (SPEECH_TO_BG_DB / 20.0) * rms(b)))
    return s.astype(np.float32), b.astype(np.float32)


def anti_clip_k(*signals: np.ndarray) -> float:
    peak = max(float(np.max(np.abs(x))) for x in signals)
    return min(1.0, CLIP_PEAK / peak) if peak > CLIP_PEAK else 1.0


def _place(u: np.ndarray, e: np.ndarray, pos: int) -> np.ndarray:
    x = u.copy()
    x[pos : pos + EV_LEN] += e
    return x


# ------------------------------------------------------------------- building


def build_split(split: str, denoiser: str = "specsub_soft"):
    rng = np.random.default_rng(SEEDS[split])
    events, src_files, event_reasons = select_event_sources(split, rng)
    n_src = len(src_files)
    skip_reasons = list(event_reasons)

    speech, sp_meta, sp_idx = speech_pool(split)
    spk_cycle = Cycler(sp_idx, rng)
    bg_pools = {g: Cycler(esc_pool(split, g), rng) for g in ("ambient", "varying")}

    quads, pairs = [], []
    in_minus, in_plus, y_minus, y_plus = [], [], [], []
    tgt_b, tgt_bpe, ref_s, ref_e = [], [], [], []

    def draw_speech(exclude: set):
        for _ in range(50):
            i = int(spk_cycle.take())
            if i not in exclude:
                s = np.asarray(speech[i], dtype=np.float32)
                if rms(s) > 1e-5:
                    return i, s
        raise ValueError("no usable speech clip")

    for f_idx, m in enumerate(src_files):
        used_spk_file: set[int] = set()
        for combo in range(2):
            bg_group = "ambient" if combo == 0 else "varying"
            placed = False
            for _attempt in range(20):
                si, s_raw = draw_speech(used_spk_file)
                bm = bg_pools[bg_group].take()
                b_raw = peak_crop(read_audio_16k(str(bm["path"])), LENGTH, rng)
                try:
                    s, b = scale_speech_bg(s_raw, b_raw)
                except ValueError as exc:
                    skip_reasons.append(f"{Path(m['path']).name} combo {combo}: {exc}")
                    continue
                if rms(b) < MIN_BG_RMS:
                    skip_reasons.append(
                        f"{Path(m['path']).name} combo {combo}: background rms "
                        f"{rms(b):.2e} below {MIN_BG_RMS}"
                    )
                    continue
                if any(
                    rms(b[pos : pos + EV_LEN]) < MIN_LOCAL_BG_RMS for pos in POSITIONS
                ):
                    skip_reasons.append(
                        f"{Path(m['path']).name} combo {combo}: local background "
                        "in an event window is practically zero"
                    )
                    continue
                used_spk_file.add(si)
                placed = True
                break
            if not placed:
                raise ValueError(
                    f"no valid pair for {Path(m['path']).name} combo {combo}"
                )

            u = s + b
            quad_id = len(quads)
            ev = events[f_idx]
            pair_specs = [(pos, lvl) for pos in POSITIONS for lvl in LEVELS]
            e_list, plus_variants = [], []
            for pos, lvl in pair_specs:
                e = ev * (
                    10.0 ** (lvl / 20.0)
                    * rms0(b[pos : pos + EV_LEN])
                    / (rms0(ev) + 1e-12)
                )
                e_list.append(e)
                plus_variants.append(_place(u, e, pos))
            k = anti_clip_k(u, *plus_variants)

            quads.append(
                dict(
                    quad_id=quad_id,
                    src_file=Path(m["path"]).name,
                    src_category=m["category"],
                    tmpl_idx=f_idx,
                    bg_group=bg_group,
                    bg_file=Path(bm["path"]).name,
                    speech_index=si,
                    speaker=sp_meta[si]["speaker"],
                    k=float(k),
                )
            )
            in_minus.append((k * u).astype(np.float32))
            y_minus.append(apply_denoiser(denoiser, (k * u).astype(np.float32)))
            tgt_b.append((k * b).astype(np.float32))
            ref_s.append((k * s).astype(np.float32))
            for (pos, lvl), e, ue in zip(pair_specs, e_list, plus_variants):
                in_plus.append((k * ue).astype(np.float32))
                y_plus.append(apply_denoiser(denoiser, (k * ue).astype(np.float32)))
                tgt = (k * b).astype(np.float32).copy()
                tgt[pos : pos + EV_LEN] += k * e
                tgt_bpe.append(tgt)
                ref_e.append((k * e).astype(np.float32))
                pairs.append(
                    dict(
                        quad_id=quad_id,
                        tmpl_idx=f_idx,
                        pos=pos,
                        lvl_db=lvl,
                        src_file=Path(m["path"]).name,
                        src_category=m["category"],
                    )
                )

    # ---- extra negatives: 900 distinct 2 s mixtures ------------------------
    # Speech is drawn from the FULL manifest speech pool of the split (the
    # bench cache holds only 120 val clips, which would force identical
    # tracks); background stays in the ambient/varying ESC pools.
    from .dataset import load_manifest

    manifest = load_manifest()
    sp_files = [
        m
        for m in manifest["speech"][split]
        if len(read_audio_16k(str(m["path"]))) >= LENGTH
        and rms(read_audio_16k(str(m["path"]))) > 1e-5
    ]
    # Two independent orderings: one for the speech-only half, one for the
    # speech+background half. Within a half every speech file is used at most
    # once (no identical track counted twice); across halves the same file may
    # appear in different mixture types, which is not an identical track.
    n_half = N_EXTRA_NEG // 2
    if len(sp_files) < n_half:
        raise ValueError(f"speech pool too small: {len(sp_files)} < {n_half}")
    order_so = [sp_files[i] for i in rng.permutation(len(sp_files))]
    order_sb = [sp_files[i] for i in rng.permutation(len(sp_files))]
    pos_so = pos_sb = 0
    bg_amb = Cycler(esc_pool(split, "ambient"), rng)
    bg_var = Cycler(esc_pool(split, "varying"), rng)
    y_extra, extra_rows = [], []
    j = 0
    while j < N_EXTRA_NEG:
        speech_only = j % 2 == 0
        if speech_only:
            sm = order_so[pos_so % len(order_so)]
            pos_so += 1
        else:
            sm = order_sb[pos_sb % len(order_sb)]
            pos_sb += 1
        s_full = read_audio_16k(str(sm["path"]))
        if len(s_full) < LENGTH:
            skip_reasons.append(f"extra neg {j}: speech shorter than 2 s, next file")
            continue
        start = int(rng.integers(0, len(s_full) - LENGTH + 1))
        s_raw = s_full[start : start + LENGTH].astype(np.float32)
        if speech_only:
            s_act = active_rms_rel(s_raw)
            if s_act < 1e-6:
                skip_reasons.append(f"extra neg {j}: silent speech, next file")
                continue
            u = (s_raw * (SPEECH_ACT_RMS / s_act)).astype(np.float32)
            bg_file, bg_group = "", ""
        else:
            bg_group = "ambient" if (j // 2) % 2 == 0 else "varying"
            bm = (bg_amb if bg_group == "ambient" else bg_var).take()
            b_raw = peak_crop(read_audio_16k(str(bm["path"])), LENGTH, rng)
            try:
                s, b = scale_speech_bg(s_raw, b_raw)
            except ValueError as exc:
                skip_reasons.append(f"extra neg {j}: {exc}, next bg")
                continue
            if rms(b) < MIN_BG_RMS:
                skip_reasons.append(f"extra neg {j}: background too quiet, next bg")
                continue
            u = s + b
            bg_file = Path(bm["path"]).name
        k = anti_clip_k(u)
        y_extra.append(apply_denoiser(denoiser, (k * u).astype(np.float32)))
        extra_rows.append(
            dict(
                neg_id=j,
                speech_only=speech_only,
                speech_file=Path(sm["path"]).name,
                speaker=sm["speaker"],
                speech_start=start,
                bg_group=bg_group,
                bg_file=bg_file,
                k=float(k),
                tmpl_idx=j % n_src,
            )
        )
        j += 1

    data = dict(
        events=events,
        in_minus=np.stack(in_minus),
        in_plus=np.stack(in_plus),
        y_minus=np.stack(y_minus),
        y_plus=np.stack(y_plus),
        y_extra=np.stack(y_extra),
        tgt_b=np.stack(tgt_b),
        tgt_bpe=np.stack(tgt_bpe),
        ref_s=np.stack(ref_s),
        ref_e=np.stack(ref_e),
    )
    meta = dict(
        split=split,
        seed=SEEDS[split],
        n_src=len(src_files),
        quads=quads,
        pairs=pairs,
        extra_negatives=extra_rows,
        skip_reasons=skip_reasons,
        src_files=[str(m["path"]) for m in src_files],
        src_categories=[m["category"] for m in src_files],
    )
    return data, meta


def verify_split(split: str, data: dict, meta: dict) -> list[str]:
    """Structural checks; returns a list of problems (empty = OK)."""
    problems = []
    n_src = meta["n_src"]
    if len(meta["quads"]) != 2 * n_src:
        problems.append(f"quads {len(meta['quads'])} != {2 * n_src}")
    if len(meta["pairs"]) != 8 * n_src:
        problems.append(f"pairs {len(meta['pairs'])} != {8 * n_src}")
    if len(data["events"]) != n_src:
        problems.append(f"events {len(data['events'])} != {n_src}")
    for i, ev in enumerate(data["events"]):
        if rms(ev) < 1e-6 or lowfreq_frac(ev) > TMPL_MAX_LOWFRAC + 1e-9:
            problems.append(f"event {i}: invalid template")
            break
    if len(data["y_extra"]) != N_EXTRA_NEG:
        problems.append(f"extra negatives {len(data['y_extra'])} != {N_EXTRA_NEG}")
    for pi, p in enumerate(meta["pairs"]):
        q = meta["quads"][p["quad_id"]]
        b = data["tgt_b"][p["quad_id"]] / q["k"]
        want = 10.0 ** (p["lvl_db"] / 20.0) * rms0(b[p["pos"] : p["pos"] + EV_LEN])
        got = rms0(data["ref_e"][pi]) / q["k"]
        if abs(20 * np.log10((got + 1e-12) / (want + 1e-12))) > 0.01:
            problems.append(f"pair {pi}: event level off ({got:.6f} vs {want:.6f})")
            break
    for key in ("in_minus", "in_plus"):
        # float32 rounding of k * x can sit a few ulp above 0.99
        if float(np.max(np.abs(data[key]))) > CLIP_PEAK + 1e-5:
            problems.append(f"{key} exceeds clip peak")
    if not np.isfinite(np.concatenate([data[k].ravel() for k in data])).all():
        problems.append("non-finite samples")
    # distinct extra negatives (no identical tracks counted twice)
    keys = [(r["speech_file"], r["bg_file"]) for r in meta["extra_negatives"]]
    if len(set(keys)) != len(keys):
        problems.append("duplicate extra negatives")
    return problems


def save_split(split: str, data: dict, meta: dict):
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{split}.npz", **data)
    (CACHE / f"{split}_meta.json").write_text(json.dumps(meta, indent=2))


def load_split(split: str):
    z = np.load(CACHE / f"{split}.npz")
    meta = json.loads((CACHE / f"{split}_meta.json").read_text())
    return {k: z[k] for k in z.files}, meta


# -------------------------------------------------------------------- detector


def detect_peaks(
    out: np.ndarray,
    tmpl: np.ndarray,
    thr: float = MIN_CORR,
    floor_rms: float = ENERGY_FLOOR_RMS,
):
    """NMS peaks of the positive normalized correlation with the centered
    template. Windows with RMS below `floor_rms` (-60 dBFS) are prohibited
    ("запрет нулевой энергии"): near-silent windows produce arbitrary
    normalized correlations. Returns (detections >= thr, all accepted peaks)."""
    out64 = np.asarray(out, dtype=np.float64)
    t = np.asarray(tmpl, dtype=np.float64)
    t = t - t.mean()
    tn = float(np.sqrt(np.dot(t, t)))
    L = len(t)
    if tn < 1e-12 or len(out64) < L:
        return [], []
    num = fftconvolve(out64, t[::-1], mode="valid")
    csum = np.concatenate(([0.0], np.cumsum(out64 * out64)))
    en = csum[L:] - csum[:-L]
    denom = np.sqrt(np.maximum(en, 0.0)) * tn
    corr = np.zeros_like(num)
    ok = en > 1e-24
    if floor_rms > 0.0:
        ok &= en >= (floor_rms**2) * L
    corr[ok] = num[ok] / denom[ok]
    inner = corr[1:-1]
    is_peak = (inner > corr[:-2]) & (inner >= corr[2:]) & (inner > 0.0)
    starts = 1 + np.flatnonzero(is_peak)
    order = starts[np.argsort(-corr[starts])]
    accepted = []
    for s in order:
        if all(abs(s - a[0]) >= MIN_PEAK_DIST for a in accepted):
            accepted.append((int(s), float(corr[s])))
    accepted.sort()
    dets = [(s, c) for s, c in accepted if c >= thr]
    return dets, accepted


def match(dets, true_start: int, tol: int = MATCH_TOL):
    """Best match within +/- tol of the true start."""
    best = None
    for s, c in dets:
        if abs(s - true_start) <= tol and (best is None or c > best[1]):
            best = (s, c)
    return best


def calibrate_threshold(
    peaks_per_clip: list[list[tuple[int, float]]],
    minutes: float,
    budget_per_min: float = FP_BUDGET_PER_MIN,
    min_corr: float = MIN_CORR,
):
    """Minimal threshold with <= budget false events per minute. Ties are never
    split: the threshold is always a whole peak-group value."""
    all_peaks = [c for peaks in peaks_per_clip for _, c in peaks if c >= min_corr]
    budget = budget_per_min * minutes
    if not all_peaks:
        return min_corr, 0.0
    if len(all_peaks) <= budget:
        return min_corr, len(all_peaks) / minutes
    values = sorted(set(all_peaks))
    for v in values:
        count = sum(1 for c in all_peaks if c >= v)
        if count <= budget:
            return float(v), count / minutes
    return float("inf"), 0.0


# -------------------------------------------------------------------- systems


def load_systems():
    """Return {name: callable(y[N,T]) -> out[N,T]} for the six frozen systems."""
    from .exp9_two_stage_bgvoice import build_model, load_phase9_ckpt, predict_array
    from .p17_gate import Experts, GateNet, gate_forward
    from .p17_windows import flux_switch_out, flux_threshold

    ex = Experts()
    systems = {}

    def env_predict(model, arch):
        def f(y):
            return predict_array(model, arch, y, batch_size=8)

        return f

    base_model, base_arch, _ = load_phase9_ckpt(CKPT)
    systems["exp11c"] = env_predict(base_model, base_arch)

    ck = torch.load(ENV42_CK, map_location="cpu", weights_only=True)
    m, arch, _ = load_phase9_ckpt(CKPT)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    systems["env42@20"] = env_predict(m, arch)

    def c3_predict(y):
        base = systems["exp11c"](y)
        return ex.c3_out(y, base)

    systems["c3w512@10"] = c3_predict

    ck = torch.load(D1_CK, map_location="cpu", weights_only=True)
    m = build_model(ck["arch"], base_ch=ck["base_ch"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    systems["D1"] = env_predict(m, ck["arch"])

    gck = torch.load(C1_CK, map_location="cpu", weights_only=True)
    gate = GateNet(freq_avg=gck.get("variant") == "c2")
    gate.load_state_dict(gck["gate"])
    gate.eval()

    def c1_predict(y):
        base = systems["exp11c"](y)
        env = ex.env_out(y)
        c3 = ex.c3_out(y, base)
        return gate_forward(gate, y, base, env, c3)

    systems["C1"] = c1_predict

    thr = flux_threshold(ex)

    def flux_predict(y):
        base = systems["exp11c"](y)
        env = ex.env_out(y)
        c3 = ex.c3_out(y, base)
        return flux_switch_out(y, env, c3, thr)

    systems["flux_switch"] = flux_predict
    return systems


def system_cache(
    split: str, name: str, data: dict, keys=("plus", "minus", "extra"), fn=None, *, cache_id=None, snapshot=False
):
    """System outputs on a split, cached on disk. `plus`/`minus` run on the
    quad members, `extra` on the extra negatives. `fn` overrides the system
    callable (phase-18 branch checkpoints, e.g. T03)."""
    path = CACHE / f"{split}_out_{name.replace('@', '_at_')}.npz"
    src = {k: data["y_" + k] for k in keys}
    # Unidentified predictors always run fresh and cannot overwrite archived outputs.
    if cache_id is not None:
        h = hashlib.sha256(f"events-v2/{cache_id}".encode())
        for key, arr in sorted(src.items()):
            h.update(f"{key}/{arr.dtype}/{arr.shape}".encode())
            h.update(np.ascontiguousarray(arr).view(np.uint8))
        path = path.with_name(f"{path.stem}_{h.hexdigest()}.npz")
    if snapshot and cache_id is None:
        raise ValueError("Unverified legacy snapshot")
    if path.exists() and cache_id is not None:
        with np.load(path, allow_pickle=False) as z:
            if all(k in z.files for k in keys):
                out = {k: z[k] for k in keys}
                if all(v.shape == src[k].shape and np.isfinite(v).all() for k, v in out.items()):
                    return out
    if snapshot:
        raise ValueError(f"Missing or invalid prediction snapshot: {path}")
    if fn is None:
        fn = load_systems()[name]
    outs = {k: fn(arr) for k, arr in src.items()}
    for k, v in outs.items():
        if v.shape != src[k].shape or not np.isfinite(v).all():
            raise ValueError(f"Invalid prediction for {name}/{k}")
    if cache_id is not None:
        with path.open("xb") as stream:
            np.savez(stream, **outs)
    return outs


# ----------------------------------------------------------------- evaluation


def collect_negative_peaks(
    outs: np.ndarray, meta_extra: list[dict], events: np.ndarray
):
    """All NMS peaks >= MIN_CORR on the extra negatives with assigned templates."""
    per_clip = []
    for i, row in enumerate(meta_extra):
        dets, _ = detect_peaks(outs[i], events[row["tmpl_idx"]], MIN_CORR)
        per_clip.append(dets)
    return per_clip


def evaluate_system(split_val: str, name: str, thr: float, fn=None, *, cache_id=None, snapshot=False):
    data, meta = load_split(split_val)
    outs = system_cache(split_val, name, data, fn=fn, cache_id=cache_id, snapshot=snapshot)
    events = data["events"]
    rows = []
    fp_total = 0
    for i, row in enumerate(meta["extra_negatives"]):
        dets, _ = detect_peaks(outs["extra"][i], events[row["tmpl_idx"]], thr)
        fp_total += len(dets)
        rows.append(
            dict(
                kind="extra_neg",
                clip=i,
                speech_only=row["speech_only"],
                src_file=row["speaker"],
                n_det=len(dets),
            )
        )
    minutes = len(meta["extra_negatives"]) * LENGTH / SR / 60.0
    fp_min = fp_total / minutes
    so = [r for r in rows if r["speech_only"]]
    sb = [r for r in rows if not r["speech_only"]]
    fp_clean = sum(r["n_det"] for r in so) / (len(so) * LENGTH / SR / 60.0)
    fp_bg = sum(r["n_det"] for r in sb) / (len(sb) * LENGTH / SR / 60.0)

    per_pair = []
    false_outside = 0
    for i, p in enumerate(meta["pairs"]):
        dets, _ = detect_peaks(outs["plus"][i], events[p["tmpl_idx"]], thr)
        m = match(dets, p["pos"])
        false_outside += sum(1 for s, _ in dets if abs(s - p["pos"]) > MATCH_TOL)
        per_pair.append(
            dict(
                pair=i,
                quad_id=p["quad_id"],
                tmpl_idx=p["tmpl_idx"],
                src_file=p["src_file"],
                src_category=p["src_category"],
                lvl_db=p["lvl_db"],
                pos=p["pos"],
                matched=m is not None,
                start_err=(m[0] - p["pos"]) if m else np.nan,
                match_corr=m[1] if m else np.nan,
            )
        )
    pos_minutes = len(meta["pairs"]) * LENGTH / SR / 60.0
    recall = {}
    for lvl in LEVELS:
        sel = [r for r in per_pair if r["lvl_db"] == lvl]
        recall[lvl] = 100.0 * float(np.mean([r["matched"] for r in sel]))
    mean_recall = 0.5 * (recall[LEVELS[0]] + recall[LEVELS[1]])
    matched = [r for r in per_pair if r["matched"]]
    med_err = (
        float(np.median([abs(r["start_err"]) for r in matched])) if matched else np.nan
    )
    med_corr = (
        float(np.median([r["match_corr"] for r in matched])) if matched else np.nan
    )

    diag = []
    for i, p in enumerate(meta["pairs"]):
        diff = outs["plus"][i] - outs["minus"][p["quad_id"]]
        e = data["ref_e"][i]
        pos, L = p["pos"], EV_LEN
        d_win = diff[pos : pos + L]
        err = d_win - e
        sdr_add = 10.0 * np.log10(
            (float(np.dot(e, e)) + 1e-20) / (float(np.dot(err, err)) + 1e-20)
        )
        proj = float(np.dot(d_win, e) / (float(np.dot(e, e)) + 1e-20))
        outside = float(np.dot(diff, diff) - np.dot(d_win, d_win))
        qi = p["quad_id"]
        win = slice(pos, pos + L)
        basis = np.column_stack((data["tgt_b"][qi, win], e, data["ref_s"][qi, win])).astype(np.float64)
        actual = outs["plus"][i, win].astype(np.float64)
        gains, _, rank, singular = np.linalg.lstsq(basis, actual, rcond=None)
        residual_rms = np.sqrt(np.mean((actual - basis @ gains)**2))
        if rank < 3:
            gains[:] = np.nan
        diag.append(
            dict(
                pair=i,
                gain_b=gains[0], gain_e=gains[1], gain_s=gains[2],
                residual_rms=residual_rms, rank=rank,
                condition=singular[0]/max(singular[-1], 1e-20),
                sdr_add_db=sdr_add,
                proj_coef=proj,
                err_out_ratio_db=10.0
                * np.log10((outside + 1e-20) / (float(np.dot(e, e)) + 1e-20)),
            )
        )
    diag_df = pd.DataFrame(diag)

    neg_diag = []
    for qi, q in enumerate(meta["quads"]):
        out_m = outs["minus"][qi]
        b = data["tgt_b"][qi]
        s = data["ref_s"][qi]
        en, es, eg, sdr = decomp_np(out_m, s, b)
        neg_diag.append(
            dict(
                quad_id=qi,
                r_b=pearson_corr(out_m, b),
                r_s=pearson_corr(out_m, s),
                rms_ratio_db=20.0 * np.log10(rms(out_m) / (rms(b) + 1e-12)),
                S_pct=es,
                N_pct=en,
                SDR=sdr,
            )
        )
    neg_df = pd.DataFrame(neg_diag)

    summary = dict(
        system=name,
        thr=thr,
        finite_threshold=bool(np.isfinite(thr)),
        val_fp_min=fp_min,
        fp_min_clean_speech=fp_clean,
        fp_min_speech_bg=fp_bg,
        recall_m12=recall[LEVELS[0]],
        recall_m20=recall[LEVELS[1]],
        mean_recall=mean_recall,
        median_start_err_samples=med_err,
        median_match_corr=med_corr,
        fp_min_outside_events=false_outside / pos_minutes,
        n_pairs=len(per_pair),
        n_matched=len(matched),
        sdr_add_median=float(diag_df["sdr_add_db"].median()),
        proj_coef_median=float(diag_df["proj_coef"].median()),
        err_out_median_db=float(diag_df["err_out_ratio_db"].median()),
        neg_r_b_median=float(neg_df["r_b"].median()),
        neg_r_s_median=float(neg_df["r_s"].median()),
        neg_S_median=float(neg_df["S_pct"].median()),
        neg_SDR_median=float(neg_df["SDR"].median()),
    )
    return summary, pd.DataFrame(per_pair), diag_df, neg_df


def calibrate_system(split_train: str, name: str):
    data, meta = load_split(split_train)
    outs = system_cache(split_train, name, data, keys=("extra",))
    per_clip = collect_negative_peaks(
        outs["extra"], meta["extra_negatives"], data["events"]
    )
    minutes = len(meta["extra_negatives"]) * LENGTH / SR / 60.0
    thr, fp_min = calibrate_threshold(per_clip, minutes)
    return thr, fp_min, minutes


def cmd_build():
    for split in ("train", "val"):
        data, meta = build_split(split)
        problems = verify_split(split, data, meta)
        if problems:
            raise ValueError(f"{split}: {problems}")
        save_split(split, data, meta)
        print(
            f"{split}: {len(meta['quads'])} quads, {len(meta['pairs'])} pairs, "
            f"{len(meta['extra_negatives'])} extra negatives, "
            f"{len(meta['skip_reasons'])} skip reasons",
            flush=True,
        )
    tr = json.loads((CACHE / "train_meta.json").read_text())
    va = json.loads((CACHE / "val_meta.json").read_text())
    overlap_src = set(tr["src_files"]) & set(va["src_files"])
    tr_spk = {q["speaker"] for q in tr["quads"]} | {
        r["speaker"] for r in tr["extra_negatives"]
    }
    va_spk = {q["speaker"] for q in va["quads"]} | {
        r["speaker"] for r in va["extra_negatives"]
    }
    overlap_spk = tr_spk & va_spk
    tr_bg = {q["bg_file"] for q in tr["quads"]}
    va_bg = {q["bg_file"] for q in va["quads"]}
    overlap_bg = tr_bg & va_bg
    print(
        f"cross-split: src overlap {len(overlap_src)}, "
        f"speaker overlap {len(overlap_spk)}, bg overlap {len(overlap_bg)}"
    )
    if overlap_src or overlap_spk or overlap_bg:
        raise ValueError(f"split overlap: {overlap_src or overlap_spk or overlap_bg}")


def cmd_check():
    for split in ("train", "val"):
        data, meta = load_split(split)
        problems = verify_split(split, data, meta)
        print(split, "verify:", problems if problems else "OK")


def cmd_run():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    METRICS.mkdir(parents=True, exist_ok=True)
    summaries, per_pair_all, diag_all, neg_all = [], [], [], []
    for name in SYSTEMS:
        thr, train_fp_min, minutes = calibrate_system("train", name)
        print(
            f"{name}: train thr {thr:.4f} (train FP/min {train_fp_min:.3f} "
            f"over {minutes:.1f} min)",
            flush=True,
        )
        summary, per_pair, diag, neg = evaluate_system("val", name, thr)
        summary["train_fp_min"] = train_fp_min
        summaries.append(summary)
        for df, tag in ((per_pair, "system"), (diag, "system"), (neg, "system")):
            df[tag] = name
        per_pair_all.append(per_pair)
        diag_all.append(diag)
        neg_all.append(neg)
        print(
            f"{name}: val FP/min {summary['val_fp_min']:.3f}, "
            f"recall -12 {summary['recall_m12']:.1f}% "
            f"-20 {summary['recall_m20']:.1f}%, mean {summary['mean_recall']:.1f}%",
            flush=True,
        )
    pd.DataFrame(summaries).round(4).to_csv(
        METRICS / "p18_events_summary.csv", index=False
    )
    pd.concat(per_pair_all).to_csv(METRICS / "p18_events_per_pair.csv", index=False)
    pd.concat(diag_all).to_csv(METRICS / "p18_events_diag.csv", index=False)
    pd.concat(neg_all).to_csv(METRICS / "p18_events_neg_diag.csv", index=False)
    print(f"saved {METRICS / 'p18_events_summary.csv'}")


def cmd_controls():
    """Detector controls on the val references (эталон, no system involved):
    the ideal targets k*(b+e) / k*b, not the input mixtures — the mixtures
    contain the primary speech 6 dB above the background, which dilutes the
    event correlation and is not what the detector ever sees."""
    data, meta = load_split("val")
    events = data["events"]
    rng = np.random.default_rng(1805)
    rows = []

    from .p18_e_block import load_thresholds
    thresholds = load_thresholds()
    if not thresholds:
        raise ValueError("Missing calibrated detector thresholds")
    scores = {}
    for i, pair in enumerate(meta["pairs"]):
        qi, pos = pair["quad_id"], pair["pos"]
        b = data["tgt_b"][qi]
        e = data["tgt_bpe"][i] - b
        t = events[pair["tmpl_idx"]]
        for label, signal in (
            ("reference", b+e), ("background", b), ("quiet_bg", 0.5*b+e),
            ("quarter_bg", 0.25*b+e), ("tenth_bg", 0.1*b+e), ("weak_event", b+0.5*e), ("inverted", b-e), ("speech", data["ref_s"][qi]),
            ("silence", np.zeros_like(b)), ("wrong_template", b+e),
            ("delay", b+np.roll(e, 640)),
        ):
            template = events[(pair["tmpl_idx"]+1) % len(events)] if label == "wrong_template" else t
            _, peaks = detect_peaks(signal, template)
            hit = match(peaks, pos + (640 if label == "delay" else 0))
            scores.setdefault((pair["lvl_db"], label), []).append(hit[1] if hit else -np.inf)
    controls = []
    for system, thr in thresholds.items():
        for level in LEVELS:
            rates = {k: 100 * np.mean(np.asarray(v) >= thr)
                     for (lvl, k), v in scores.items() if lvl == level}
            controls.append(dict(system=system, thr=thr, level=level, **rates,
                                 reference_ok=rates["reference"] >= 95,
                                 rewards_bg_loss=max(rates[k] for k in ("quiet_bg", "quarter_bg", "tenth_bg")) > rates["reference"]))
    pd.DataFrame(controls).to_csv(METRICS / "p18_controls_operating.csv", index=False)
    # 1. reference: detect on the ideal positive targets k*(b+e), per level.
    # Both levels must pass independently, including the weaker reference.
    for lvl in LEVELS:
        n_match, tot, corrs = 0, 0, []
        for i, p in enumerate(meta["pairs"]):
            if p["lvl_db"] != lvl:
                continue
            tot += 1
            dets, _ = detect_peaks(data["tgt_bpe"][i], events[p["tmpl_idx"]], MIN_CORR)
            m = match(dets, p["pos"])
            if m:
                n_match += 1
                corrs.append(m[1])
        frac = n_match / tot
        med = float(np.median(corrs)) if corrs else float("nan")
        rows.append(
            dict(
                control=f"reference_{int(lvl)}db",
                value=100.0 * frac,
                median_corr=round(med, 4),
                expect=">=95",
                ok=frac >= 0.95,
            )
        )

    # 2. silence
    n_det = len(detect_peaks(np.zeros(LENGTH), events[0], MIN_CORR)[0])
    rows.append(dict(control="silence", value=float(n_det), expect="0", ok=n_det == 0))

    # 3. shuffled template on the ideal positive targets
    n_match = 0
    for i, p in enumerate(meta["pairs"]):
        t = events[p["tmpl_idx"]].copy()
        rng.shuffle(t)
        dets, _ = detect_peaks(data["tgt_bpe"][i], t, MIN_CORR)
        if match(dets, p["pos"]):
            n_match += 1
    frac = n_match / len(meta["pairs"])
    rows.append(
        dict(
            control="shuffled_template",
            value=100.0 * frac,
            expect="<=5",
            ok=frac <= 0.05,
        )
    )

    # 4. known delay (+40 ms): the -12 dB event placed at pos+delay on the
    #    ideal negative target k*b
    delay = 640
    n_ok, n_tot = 0, 0
    for qi, q in enumerate(meta["quads"]):
        p = meta["pairs"][4 * qi]  # first pair of the quad: pos A, -12 dB
        pos = p["pos"] + delay
        if pos + EV_LEN > LENGTH:
            continue
        n_tot += 1
        x = data["tgt_b"][qi].copy()
        x[pos : pos + EV_LEN] += data["ref_e"][4 * qi]
        dets, _ = detect_peaks(x, events[q["tmpl_idx"]], MIN_CORR)
        m = match(dets, pos)
        if m and abs(m[0] - pos) <= MATCH_TOL:
            n_ok += 1
    frac = n_ok / n_tot if n_tot else 1.0
    rows.append(
        dict(control="known_delay", value=100.0 * frac, expect=">=95", ok=frac >= 0.95)
    )

    # 5. exact match: the template inside a zero signal (above the floor)
    x = np.zeros(LENGTH)
    x[POSITIONS[0] : POSITIONS[0] + EV_LEN] = events[0]
    dets, _ = detect_peaks(x, events[0], MIN_CORR)
    m = match(dets, POSITIONS[0])
    ok5 = m is not None and abs(m[0] - POSITIONS[0]) <= MATCH_TOL and m[1] > 0.99
    rows.append(
        dict(
            control="exact_match",
            value=float(m[1]) if m else 0.0,
            expect="corr>0.99 at start",
            ok=bool(ok5),
        )
    )

    # 6. clip without event: ideal negative target k*b with its quad template;
    #    detections near either event position. A handful over hundreds of
    #    windows is the honest background-template noise floor (<= 2%).
    n_det, n_pos = 0, 0
    for qi, q in enumerate(meta["quads"]):
        dets, _ = detect_peaks(data["tgt_b"][qi], events[q["tmpl_idx"]], MIN_CORR)
        for pp in meta["pairs"][4 * qi : 4 * qi + 4]:
            n_pos += 1
            n_det += sum(1 for s, _ in dets if abs(s - pp["pos"]) <= MATCH_TOL)
    rate = n_det / n_pos if n_pos else 0.0
    rows.append(
        dict(
            control="no_event_clip",
            value=float(n_det),
            expect="<=2% of positions",
            ok=rate <= 0.02,
        )
    )

    # 7. energy floor: a near-silent window must never produce a detection
    x = np.zeros(LENGTH)
    x[POSITIONS[0] : POSITIONS[0] + EV_LEN] = 1e-4 * events[0]  # rms ~4e-5
    n_det = len(detect_peaks(x, events[0], MIN_CORR)[0])
    rows.append(
        dict(control="energy_floor", value=float(n_det), expect="0", ok=n_det == 0)
    )

    df = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    df.to_csv(METRICS / "p18_events_controls_v2.csv", index=False)
    print(df.to_string())
    failed = df[~df["ok"]]
    if len(failed):
        print("CONTROL FAILURES:", failed["control"].tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--controls", action="store_true")
    a = p.parse_args()
    if a.build:
        cmd_build()
    if a.check:
        cmd_check()
    if a.run:
        cmd_run()
    if a.controls:
        cmd_controls()
    if not (a.build or a.check or a.run or a.controls):
        p.error("need one of --build/--check/--run/--controls")


if __name__ == "__main__":
    main()
