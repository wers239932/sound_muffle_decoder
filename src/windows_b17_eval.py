"""Read-only CPU re-evaluation of B17 milestones as they arrive on Windows."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .b15_eval import evaluate
from .b17_clean import clean_guard
from .b17_guard import verify_rows, NOISY, SHIFTS, EVENTS
from .b17_voice import (HOME, ARCH, ARMS, WEIGHTS, WEIGHT_HASH, digest, panel,
                        measure, check, build_model, load_phase9_ckpt, _atomic_csv)
from .laptop_train import _load_data


def tails(rows):
    for group in SHIFTS + EVENTS:
        key = group + "_delta" if group in SHIFTS else "event_sdr"
        part = [r for r in rows if (r["group"] in NOISY if group in SHIFTS else r["group"] == group)]
        for rank, row in enumerate(sorted(part, key=lambda r: r[key])[:5], 1):
            yield dict(test=group, rank=rank, scene=row["scene"], template=row.get("template", ""),
                       metric=key, db=row[key], gain=row.get("gain"))


def audit(model, dest, data, voices, sha):
    dest.mkdir(parents=True, exist_ok=True)
    summary, rows = evaluate(model, ARCH, *data, extended=True)
    verify_rows(rows, summary)
    clips, groups = measure(model, voices)
    for name, frame in (("clips", pd.DataFrame(rows)), ("worst", pd.DataFrame(tails(rows))),
                        ("voice", clips), ("voice_groups", groups.reset_index())):
        _atomic_csv(frame, dest/(name+".csv"))
    tmp = dest/"summary.tmp"
    tmp.write_text(json.dumps(dict(sha256=sha, metrics=summary), allow_nan=False, indent=2))
    tmp.replace(dest/"summary.json")
    print("verified", dest, flush=True)


def main(seed, hours):
    torch.set_num_threads(3)
    root = HOME/"cpu_probe"
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("exp11c mismatch")
    with np.load(root/"data/val_quiet.npz") as q, np.load(root/"data/events.npz") as e:
        data = _load_data(root, "val"), dict(q), dict(e)
    voices = panel()
    out = HOME.parent/"windows_eval"/f"s{seed}"
    audit(load_phase9_ckpt(WEIGHTS)[0], out/"exp11c", data, voices, WEIGHT_HASH)
    bundle = (HOME/"bundle.sha256").read_text().strip()
    end = time.monotonic() + hours*3600
    done = {}
    while True:
        for arm, (width, _) in ARMS.items():
            for step in (625, 1250):
                path = HOME/"full"/f"s{seed}"/arm/f"step-{step:06}.zip"
                side = path.with_suffix(".sha256")
                if not (path.exists() and side.exists()):
                    continue
                sha = side.read_text().strip()
                if done.get(path) == sha:
                    continue
                try:
                    ck = check(path, sha, bundle, arm, seed, 1250, step)
                    model = build_model(ARCH, base_ch=width)
                    model.load_state_dict(ck["model"])
                    audit(model, out/f"{arm}_{step}", data, voices, sha)
                    folder = out/f"{arm}_{step}"
                    clean, ranked = clean_guard(pd.read_csv(out/"exp11c/voice.csv"),
                                                pd.read_csv(folder/"voice.csv"))
                    _atomic_csv(ranked, folder/"v4_clean.csv")
                    print(clean, flush=True)
                    done[path] = sha
                except Exception as exc:
                    print("rejected", path, repr(exc), flush=True)
        if len(done) == 8 or time.monotonic() >= end:
            break
        time.sleep(60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--hours", type=float, default=0)
    main(**vars(p.parse_args()))
