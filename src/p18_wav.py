"""Phase 18 block F: local WAV exports on a common scale.

Per mixed-val family two fixed examples (deterministic choice: the two
lowest clip indices of the family), plus a diagnostic selection of the worst
clean clips and lost weak events. For every exported clip the following are
saved: input, reference (background sum), exp11c, c3w512, D1 45@41, C1 45@3
and the finalist (D1 — no pilot passed the phase-18 thresholds).

A separate blind 4AFC selection uses anonymous names and an independent
per-task permutation; the key is written to a separate file.

All files share one scale: no per-file normalisation, only a global
anti-clip guard identical across systems of the same clip.

Commands:
  python -m src.p18_wav            # export everything under results/listening/p18
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .exp11b_real_pit_and_asr import ROOT
from .p17_scenes import load_split
from .p18_events import load_systems

OUT = ROOT / "results" / "listening" / "p18"
SR = 16000
CLIP_GUARD = 0.99


def write_wav(path: Path, x: np.ndarray, guard: float):
    """Write on the common scale; only the shared anti-clip guard applies."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > guard:
        x = x * (guard / peak)
    sf.write(str(path), x.astype(np.float32), SR)


def pick_examples(mrows) -> dict:
    """Two fixed examples per family: the two lowest clip indices."""
    out = {}
    for i, r in enumerate(mrows):
        if r["group"] == "clean":
            continue
        out.setdefault(r["family"], [])
        if len(out[r["family"]]) < 2:
            out[r["family"]].append(i)
    return out


def worst_clean_and_lost_events():
    """Worst clean clips (highest clean RMS on normal_val) and lost weak
    events (val pairs where D1 missed at -12 dB)."""
    from .p17_gate import load_set

    va, va_meta = load_set("normal_val")
    kinds = [m.get("group", m["class"]) for m in va_meta]
    df = pd.read_csv(ROOT / "runs" / "specsub_soft" / "p17_env45c4" / "val_41.csv")
    clean_idx = [i for i, k in enumerate(kinds) if k == "clean"]
    rms_map = {i: float(df["rms_db"].iloc[i]) for i in clean_idx}
    worst = sorted(clean_idx, key=lambda i: -rms_map[i])[:4]

    # lost events: D1 val pairs missed at -12 dB
    from .p18_events import evaluate_system

    thr = None
    for path in sorted((ROOT / "results" / "metrics").glob("p18_*events_summary*.csv")):
        d = pd.read_csv(path)
        hit = d[d["system"] == "D1"] if "system" in d.columns else []
        if len(hit) and "thr" in d.columns:
            thr = float(hit["thr"].iloc[0])
            break
    _s, per_pair, _d, _n = evaluate_system("val", "D1", thr)
    lost = per_pair[(~per_pair["matched"]) & (per_pair["lvl_db"] == -12.0)]
    lost = lost.sort_values("pair").head(4)
    return worst, lost, va


def cmd_export():
    systems = load_systems()
    mv, mrows = load_split("val")
    examples = pick_examples(mrows)

    fam_dir = OUT / "families"
    fam_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for fam, clips in sorted(examples.items()):
        for i in clips:
            r = mrows[i]
            y = mv["input"][i]
            base = mv["base"][i]
            refs = {
                "input": y,
                "reference": mv["noise"][i],
                "exp11c": base,
                "c3w512": systems["c3w512@10"](y[None, :])[0],
                "D1": systems["D1"](y[None, :])[0],
                "C1": systems["C1"](y[None, :])[0],
            }
            for name, x in refs.items():
                path = fam_dir / f"{fam}_clip{i:03d}_{name}.wav"
                write_wav(path, x, CLIP_GUARD)
            index.append(
                dict(
                    family=fam,
                    clip=i,
                    group=r["group"],
                    snr_db=r["snr_db"],
                    lvl2_db=r["lvl2_db"],
                )
            )
    (OUT / "families_index.json").write_text(json.dumps(index, indent=2))
    print(f"families: {len(index)} clips exported", flush=True)

    # diagnostics: worst clean + lost events
    diag_dir = OUT / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    worst, lost, va = worst_clean_and_lost_events()
    for i in worst:
        y = va["input"][i]
        for name, x in (
            ("input", y),
            ("reference", va["noise"][i]),
            ("exp11c", systems["exp11c"](y[None, :])[0]),
            ("D1", systems["D1"](y[None, :])[0]),
            ("C1", systems["C1"](y[None, :])[0]),
        ):
            write_wav(diag_dir / f"worstclean_{i:03d}_{name}.wav", x, CLIP_GUARD)
    print(f"diagnostics: {len(worst)} worst clean clips", flush=True)

    from .p18_events import load_split as load_events, system_cache

    ev_data, ev_meta = load_events("val")
    outs = system_cache("val", "D1", ev_data)
    for _, r in lost.iterrows():
        pi = int(r["pair"])
        y = ev_data["y_plus"][pi]
        for name, x in (
            ("input", y),
            ("reference", ev_data["tgt_bpe"][pi]),
            ("exp11c", systems["exp11c"](y[None, :])[0]),
            ("D1", outs["plus"][pi]),
            ("C1", systems["C1"](y[None, :])[0]),
        ):
            write_wav(diag_dir / f"lostevent_pair{pi:03d}_{name}.wav", x, CLIP_GUARD)
    print(f"diagnostics: {len(lost)} lost events", flush=True)

    # blind 4AFC: reference vs four systems, anonymous names, per-task
    # permutation, key in a separate file
    blind_dir = OUT / "blind_4afc"
    blind_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1806)
    key = []
    task = 0
    for fam, clips in sorted(examples.items()):
        for i in clips:
            y = mv["input"][i]
            cand = {
                "A_exp11c": systems["exp11c"](y[None, :])[0],
                "B_c3w512": systems["c3w512@10"](y[None, :])[0],
                "C_D1": systems["D1"](y[None, :])[0],
                "D_C1": systems["C1"](y[None, :])[0],
            }
            order = rng.permutation(list(cand.keys()))
            for slot, cname in enumerate(order):
                write_wav(
                    blind_dir / f"task{task:02d}_{slot}.wav", cand[cname], CLIP_GUARD
                )
            write_wav(
                blind_dir / f"task{task:02d}_reference.wav", mv["noise"][i], CLIP_GUARD
            )
            write_wav(blind_dir / f"task{task:02d}_input.wav", y, CLIP_GUARD)
            key.append(
                dict(
                    task=task,
                    family=fam,
                    clip=i,
                    slots={str(s): c for s, c in enumerate(order)},
                )
            )
            task += 1
    (OUT / "blind_4afc_key.json").write_text(json.dumps(key, indent=2))
    print(f"blind 4AFC: {task} tasks", flush=True)
    print(f"exported to {OUT}", flush=True)


def main():
    p = argparse.ArgumentParser()
    a = p.parse_args()
    cmd_export()


if __name__ == "__main__":
    main()
