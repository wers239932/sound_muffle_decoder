"""Phase 18 block R, R03: long recording, hard joints vs overlaps.

12 continuous 8 s fragments (train split): speech 6 dB above continuous
ambient background, plus two weak events at -12 dB vs the local background
RMS — event A straddling the 2 s chunk boundary at 2.0 s, event B fully
inside a window at 4.5 s. The classical denoiser (specsub_soft) runs once
over the whole fragment; the frozen system (D1 and C1) is applied either to
the whole 8 s clip or in 2 s chunks: hard joints (concatenation), 50%
overlap (1 s hop) and 75% overlap (0.5 s hop), the latter two blended with
a triangular overlap-add window.

Measured per mode: detection of the boundary event A and the inside event B
(calibrated thresholds), the maximum sample-to-sample jump at the joints vs
inside, the false tail after event B (deviation from the event-free output
above 10% of the event RMS) and the wall-clock cost per minute of audio.

Commands:
  python -m src.p18_r03            # build fragments + run + report
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from .dataset import read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import ROOT
from .p17_scenes import Cycler, esc_pool, peak_crop, speech_pool
from .p18_events import (
    EV_LEN,
    LENGTH,
    SEEDS,
    SR,
    anti_clip_k,
    detect_peaks,
    match,
    rms0,
    scale_speech_bg,
    select_event_sources,
)
from .p18_r02 import system_thr

RUNS = ROOT / "runs" / "specsub_soft"
CACHE = RUNS / "p18_r03"
METRICS = ROOT / "results" / "metrics"
N_FRAG = 12
FRAG_LEN = 4 * LENGTH  # 8 s
BOUNDARY = LENGTH  # 2.0 s
POS_A = LENGTH - EV_LEN // 2  # event A straddles the boundary
POS_B = int(4.5 * SR)  # inside the 4-6 s window
LVL_DB = -12.0
SEED = 1807
MATCH_TOL = 320
MODES = ("whole", "hard", "ov50", "ov75")
TAIL_REL = 0.10  # tail threshold: 10% of the event RMS


def chunked(fn, y: np.ndarray, hop: int) -> np.ndarray:
    """2 s chunks with `hop` stride, triangular overlap-add."""
    n_chunks = 1 + (len(y) - LENGTH) // hop
    chunks = np.stack([y[i * hop : i * hop + LENGTH] for i in range(n_chunks)])
    out = fn(chunks)
    acc = np.zeros(len(y), dtype=np.float64)
    wsum = np.zeros(len(y), dtype=np.float64)
    ramp = np.minimum(
        np.arange(1, LENGTH + 1, dtype=np.float64),
        np.arange(LENGTH, 0, -1, dtype=np.float64),
    )
    for i in range(n_chunks):
        s = i * hop
        acc[s : s + LENGTH] += ramp * out[i]
        wsum[s : s + LENGTH] += ramp
    return (acc / wsum).astype(np.float32)


def hard(fn, y: np.ndarray) -> np.ndarray:
    n = len(y) // LENGTH
    out = fn(y[: n * LENGTH].reshape(n, LENGTH))
    return out.reshape(-1)


def run_mode(fn, y: np.ndarray, mode: str) -> np.ndarray:
    if mode == "whole":
        return fn(y[None, :])[0]
    if mode == "hard":
        return hard(fn, y)
    if mode == "ov50":
        return chunked(fn, y, LENGTH // 2)
    if mode == "ov75":
        return chunked(fn, y, LENGTH // 4)
    raise ValueError(mode)


def tile_to(x: np.ndarray, length: int) -> np.ndarray:
    """Repeat a source until it covers `length` samples (8 s fragments from
    2-5 s sources; the loop seam is far from the events)."""
    if len(x) >= length:
        return x
    reps = -(-length // len(x))
    return np.tile(x, reps)[:length]


def build_fragments():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "fragments.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}, json.loads(
            (CACHE / "fragments_meta.json").read_text()
        )

    tmpl_rng = np.random.default_rng(SEEDS["train"])
    events, _src_files, _ = select_event_sources("train", tmpl_rng)
    n_src = len(events)

    rng = np.random.default_rng(SEED)
    speech, sp_meta, sp_idx = speech_pool("train")
    spk_cycle = Cycler(sp_idx, rng)
    bg_cycle = Cycler(esc_pool("train", "ambient"), rng)

    rows = []
    y_ev, y_noev, e_rms = [], [], []
    for i in range(N_FRAG):
        si = int(spk_cycle.take())
        s_raw = tile_to(np.asarray(speech[si], dtype=np.float32), FRAG_LEN)
        bm = bg_cycle.take()
        b_raw = peak_crop(
            tile_to(read_audio_16k(str(bm["path"])), FRAG_LEN), FRAG_LEN, rng
        )
        s, b = scale_speech_bg(s_raw, b_raw)
        u = s + b

        ta, tb = events[i % n_src], events[(i + 1) % n_src]
        amp_a = (
            10.0 ** (LVL_DB / 20.0)
            * rms0(b[POS_A : POS_A + EV_LEN])
            / (rms0(ta) + 1e-12)
        )
        amp_b = (
            10.0 ** (LVL_DB / 20.0)
            * rms0(b[POS_B : POS_B + EV_LEN])
            / (rms0(tb) + 1e-12)
        )
        v_ev, v_no = u.copy(), u.copy()
        v_ev[POS_A : POS_A + EV_LEN] += ta * amp_a
        v_ev[POS_B : POS_B + EV_LEN] += tb * amp_b
        k = anti_clip_k(v_ev, v_no)
        y_ev.append(apply_denoiser("specsub_soft", (k * v_ev).astype(np.float32)))
        y_noev.append(apply_denoiser("specsub_soft", (k * v_no).astype(np.float32)))
        e_rms.append((rms0(ta * amp_a) * float(k), rms0(tb * amp_b) * float(k)))
        rows.append(
            dict(
                frag=i,
                tmpl_a_idx=int(i % n_src),
                tmpl_b_idx=int((i + 1) % n_src),
                speaker=sp_meta[si]["speaker"],
                bg_file=bm["path"],
            )
        )
        print(f"fragment {i + 1}/{N_FRAG} built", flush=True)

    data = dict(
        y_ev=np.stack(y_ev),
        y_noev=np.stack(y_noev),
        e_rms=np.asarray(e_rms, dtype=np.float64),
    )
    np.savez(path, **data)
    (CACHE / "fragments_meta.json").write_text(json.dumps(rows))
    return data, rows


def max_jump(x: np.ndarray, joints: list[int]) -> tuple[float, float]:
    """Max |x[t]-x[t-1]| at the joints vs away from them (>= 64 samples)."""
    d = np.abs(np.diff(x.astype(np.float64)))
    at = [d[j - 1] for j in joints if 0 < j < len(d)]
    mask = np.ones(len(d), dtype=bool)
    for j in joints:
        if 0 < j < len(d):
            mask[max(0, j - 64) : j + 64] = False
    return (float(np.max(at)) if at else 0.0, float(np.max(d[mask])))


def false_tail(out_ev: np.ndarray, out_no: np.ndarray, rms_b: float) -> float:
    """Seconds after event B's end where the deviation stays above 10% of
    the event RMS (0 when it never exceeds the threshold)."""
    start = POS_B + EV_LEN
    dev = np.abs(out_ev[start:].astype(np.float64) - out_no[start:].astype(np.float64))
    above = np.flatnonzero(dev > TAIL_REL * rms_b)
    if len(above) == 0:
        return 0.0
    return float((above[-1] + 1) / SR)


def cmd_run(systems=None, thresholds=None, prefix="p18_r03"):
    from .p18_events import load_systems

    torch.set_num_threads(min(6, torch.get_num_threads()))
    data, rows = build_fragments()
    tmpl_rng = np.random.default_rng(SEEDS["train"])
    events, _src, _ = select_event_sources("train", tmpl_rng)
    if systems is None:
        loaded = load_systems()
        systems = {name: loaded[name] for name in ("D1", "C1")}

    out_rows = []
    for name, fn in systems.items():
        thr = system_thr(name) if thresholds is None else thresholds[name]
        # c3/C1 hard-codes a 2 s output (gate_to_samples uses a fixed
        # length), so an 8 s whole-clip pass is impossible for C1: long
        # recordings must be processed in 2 s windows.
        modes = MODES[1:] if name == "C1" else MODES
        if name == "C1":
            print(
                "C1: whole-clip mode unsupported (c3 fixed 2 s output) "
                "- windowed modes only",
                flush=True,
            )
        t_start = {m: 0.0 for m in modes}
        n_start = {m: 0 for m in modes}
        for i, r in enumerate(rows):
            ta = events[r["tmpl_a_idx"]]
            tb = events[r["tmpl_b_idx"]]
            rms_a, rms_b = data["e_rms"][i]
            for mode in modes:
                t0 = time.time()
                out_ev = run_mode(fn, data["y_ev"][i], mode)
                out_no = run_mode(fn, data["y_noev"][i], mode)
                dt = time.time() - t0
                t_start[mode] += dt
                n_start[mode] += 2 * FRAG_LEN / SR / 60.0

                da, _ = detect_peaks(out_ev, ta, thr)
                ma = match(da, POS_A, MATCH_TOL)
                db, _ = detect_peaks(out_ev, tb, thr)
                mb = match(db, POS_B, MATCH_TOL)
                joints = [BOUNDARY] if mode == "hard" else []
                if mode in ("ov50", "ov75"):
                    hop = LENGTH // 2 if mode == "ov50" else LENGTH // 4
                    joints = [j * hop for j in range(1, 1 + (FRAG_LEN - LENGTH) // hop)]
                j_at, j_in = max_jump(out_ev, joints)
                out_rows.append(
                    dict(
                        system=name,
                        frag=i,
                        mode=mode,
                        evA=ma is not None,
                        evB=mb is not None,
                        jump_joint=j_at,
                        jump_inside=j_in,
                        tail_s=false_tail(out_ev, out_no, rms_b),
                        sec_per_min=dt / (2 * FRAG_LEN / SR / 60.0),
                    )
                )
            print(f"{name} fragment {i + 1}/{N_FRAG} done", flush=True)
        for mode in modes:
            print(
                f"{name} {mode}: {t_start[mode] / n_start[mode]:.2f} s/min", flush=True
            )

    df = pd.DataFrame(out_rows)
    df.to_csv(METRICS / f"{prefix}_perfrag.csv", index=False)
    summ = df.groupby(["system", "mode"]).agg(
        evA_frac=("evA", "mean"),
        evB_frac=("evB", "mean"),
        jump_joint_max=("jump_joint", "max"),
        jump_inside_median=("jump_inside", "median"),
        tail_s_median=("tail_s", "median"),
        tail_s_max=("tail_s", "max"),
        sec_per_min_median=("sec_per_min", "median"),
    )
    summ.round(4).to_csv(METRICS / f"{prefix}_summary.csv")
    print(summ.round(3).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    a = p.parse_args()
    cmd_run()


if __name__ == "__main__":
    main()
