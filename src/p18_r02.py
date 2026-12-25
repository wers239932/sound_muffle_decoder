"""Phase 18 block R, R02: two simultaneous weak events.

64 fixed scenes (each built from a different event source file, train split
only): speech + continuous background with the primary speech 6 dB above the
background, plus event 1 (128 ms transient, -12 dB vs the local background
RMS at 0.625 s). A second event from a different source file is added after
event 1 at gaps of 0 / 64 / 256 ms and levels of 0 / -6 dB relative to event
1's actual RMS. Controls keep each sound separately: the scene with event 1
only, and per condition the scene with event 2 only (same position and
level as in the dual mixture).

For the frozen D1 and C1 (thresholds reused from the phase-18 event
calibration) the fraction of scenes with both templates recovered is
measured, plus the loss of the weaker component (event 2 at -6 dB) against
its single-event control.

Commands:
  python -m src.p18_r02            # build scenes + run systems + report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    POSITIONS,
    SEEDS,
    SR,
    anti_clip_k,
    detect_peaks,
    match,
    rms0,
    scale_speech_bg,
    select_event_sources,
)

RUNS = ROOT / "runs" / "specsub_soft"
CACHE = RUNS / "p18_r02"
METRICS = ROOT / "results" / "metrics"
N_SCENES = 64
GAPS_MS = (0.0, 64.0, 256.0)
LEVELS2_DB = (0.0, -6.0)
LVL1_DB = -12.0
POS1 = POSITIONS[0]
SEED = 1805
MATCH_TOL = 320
N_COND = len(GAPS_MS) * len(LEVELS2_DB)


def build_scenes():
    """64 scenes: 1 event-1 control + 6 event-2 controls + 6 dual mixtures."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out_path = CACHE / "scenes.npz"
    if out_path.exists():
        z = np.load(out_path)
        return {k: z[k] for k in z.files}, json.loads(
            (CACHE / "scenes_meta.json").read_text()
        )

    # templates: bit-identical to the p18_events train templates (the
    # calibrated thresholds apply to exactly these crops)
    tmpl_rng = np.random.default_rng(SEEDS["train"])
    events, src_files, _reasons = select_event_sources("train", tmpl_rng)
    n_src = len(src_files)
    if n_src < 3:
        raise ValueError("need at least three event source files")

    rng = np.random.default_rng(SEED)

    speech, sp_meta, sp_idx = speech_pool("train")
    spk_cycle = Cycler(sp_idx, rng)
    bg_cycle = Cycler(esc_pool("train", "ambient"), rng)

    rows = []
    y_ctrl1, y_ctrl2, y_dual = [], [], []
    for i in range(N_SCENES):
        si = int(spk_cycle.take())
        s_raw = np.asarray(speech[si], dtype=np.float32)
        bm = bg_cycle.take()
        b_raw = peak_crop(read_audio_16k(str(bm["path"])), LENGTH, rng)
        s, b = scale_speech_bg(s_raw, b_raw)
        u = s + b

        tmpl1 = events[i % n_src]
        tmpl2 = events[(i + 1) % n_src]

        amp1 = (
            10.0 ** (LVL1_DB / 20.0)
            * rms0(b[POS1 : POS1 + EV_LEN])
            / (rms0(tmpl1) + 1e-12)
        )
        e1 = tmpl1 * amp1
        rms_e1 = rms0(e1)

        # variants: [0] event-1 control, [1 + c] event-2 control of condition
        # c, [1 + N_COND + c] dual mixture of condition c
        variants = [u.copy() for _ in range(1 + 2 * N_COND)]
        variants[0][POS1 : POS1 + EV_LEN] += e1
        cond_rows = []
        for ci, gap_ms in enumerate(GAPS_MS):
            pos2 = POS1 + EV_LEN + int(round(gap_ms / 1000.0 * SR))
            if pos2 + EV_LEN > LENGTH:
                raise ValueError(f"event 2 at {gap_ms} ms exceeds the clip")
            for li, lvl2 in enumerate(LEVELS2_DB):
                c = ci * len(LEVELS2_DB) + li
                amp2 = rms_e1 * 10.0 ** (lvl2 / 20.0) / (rms0(tmpl2) + 1e-12)
                e2 = tmpl2 * amp2
                variants[1 + c][pos2 : pos2 + EV_LEN] += e2
                variants[1 + N_COND + c][POS1 : POS1 + EV_LEN] += e1
                variants[1 + N_COND + c][pos2 : pos2 + EV_LEN] += e2
                cond_rows.append((c, gap_ms, lvl2, pos2, float(rms0(e2))))
        k = anti_clip_k(*variants)
        for c, gap_ms, lvl2, pos2, rms_e2 in cond_rows:
            y = apply_denoiser(
                "specsub_soft",
                (k * variants[1 + N_COND + c]).astype(np.float32),
            )
            y_dual.append(y)
            rows.append(
                dict(
                    scene=i,
                    cond=c,
                    gap_ms=gap_ms,
                    lvl2_db=lvl2,
                    pos1=POS1,
                    pos2=pos2,
                    tmpl1_idx=int(i % n_src),
                    tmpl2_idx=int((i + 1) % n_src),
                    file1=Path(src_files[i % n_src]["path"]).name,
                    file2=Path(src_files[(i + 1) % n_src]["path"]).name,
                    rms_e1=rms_e1 * float(k),
                    rms_e2=rms_e2 * float(k),
                    speaker=sp_meta[si]["speaker"],
                    bg_file=Path(bm["path"]).name,
                )
            )
        y_ctrl1.append(
            apply_denoiser("specsub_soft", (k * variants[0]).astype(np.float32))
        )
        for c in range(N_COND):
            y_ctrl2.append(
                apply_denoiser("specsub_soft", (k * variants[1 + c]).astype(np.float32))
            )
        print(f"scene {i + 1}/{N_SCENES} built", flush=True)

    data = dict(
        y_ctrl1=np.stack(y_ctrl1),
        y_ctrl2=np.stack(y_ctrl2).reshape(N_SCENES, N_COND, LENGTH),
        y_dual=np.stack(y_dual).reshape(N_SCENES, N_COND, LENGTH),
    )
    np.savez(out_path, **data)
    (CACHE / "scenes_meta.json").write_text(json.dumps(rows))
    return data, rows


def system_thr(name: str) -> float:
    for path in sorted(METRICS.glob("p18_*events_summary*.csv")):
        df = pd.read_csv(path)
        if "system" in df.columns and "thr" in df.columns:
            hit = df[df["system"] == name]
            if len(hit):
                return float(hit["thr"].iloc[0])
    raise KeyError(f"no calibrated threshold for {name}")


def cmd_build():
    from .p18_events import load_systems

    torch.set_num_threads(min(6, torch.get_num_threads()))
    data, rows = build_scenes()
    tmpl_rng = np.random.default_rng(SEEDS["train"])
    events, _src_files, _ = select_event_sources("train", tmpl_rng)
    systems = load_systems()

    out_rows = []
    for name in ("D1", "C1"):
        fn = systems[name]
        thr = system_thr(name)
        y1 = fn(data["y_ctrl1"])
        y2 = fn(data["y_ctrl2"].reshape(-1, LENGTH)).reshape(N_SCENES, N_COND, LENGTH)
        yd = fn(data["y_dual"].reshape(-1, LENGTH)).reshape(N_SCENES, N_COND, LENGTH)
        for r in rows:
            i, c = r["scene"], r["cond"]
            t1 = events[r["tmpl1_idx"]]
            t2 = events[r["tmpl2_idx"]]
            d1c, _ = detect_peaks(y1[i], t1, thr)
            m1c = match(d1c, r["pos1"], MATCH_TOL)
            d2c, _ = detect_peaks(y2[i, c], t2, thr)
            m2c = match(d2c, r["pos2"], MATCH_TOL)
            dd1, _ = detect_peaks(yd[i, c], t1, thr)
            m1 = match(dd1, r["pos1"], MATCH_TOL)
            dd2, _ = detect_peaks(yd[i, c], t2, thr)
            m2 = match(dd2, r["pos2"], MATCH_TOL)
            out_rows.append(
                dict(
                    system=name,
                    scene=i,
                    cond=c,
                    gap_ms=r["gap_ms"],
                    lvl2_db=r["lvl2_db"],
                    ctrl1_detected=m1c is not None,
                    ctrl2_detected=m2c is not None,
                    ev1_detected=m1 is not None,
                    ev2_detected=m2 is not None,
                    both=(m1 is not None) and (m2 is not None),
                )
            )
        df = pd.DataFrame([r for r in out_rows if r["system"] == name])
        print(f"R02 {name}:", flush=True)
        print(
            df.groupby(["gap_ms", "lvl2_db"])
            .agg(
                both_frac=("both", "mean"),
                ev1_frac=("ev1_detected", "mean"),
                ev2_frac=("ev2_detected", "mean"),
                ctrl1_frac=("ctrl1_detected", "mean"),
                ctrl2_frac=("ctrl2_detected", "mean"),
            )
            .round(3)
            .to_string(),
            flush=True,
        )

    df = pd.DataFrame(out_rows)
    df.to_csv(METRICS / "p18_r02_perclip.csv", index=False)
    summ = df.groupby(["system", "gap_ms", "lvl2_db"]).agg(
        both_frac=("both", "mean"),
        ev1_frac=("ev1_detected", "mean"),
        ev2_frac=("ev2_detected", "mean"),
        ctrl1_frac=("ctrl1_detected", "mean"),
        ctrl2_frac=("ctrl2_detected", "mean"),
    )
    summ.round(4).to_csv(METRICS / "p18_r02_summary.csv")
    print(summ.round(3).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    a = p.parse_args()
    cmd_build()


if __name__ == "__main__":
    main()
