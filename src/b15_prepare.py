"""Build a local, immutable B15 upload from the verified laptop train/val panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

import numpy as np

from .denoisers import apply_denoiser
from .laptop_prepare import WEIGHTS, digest
from .laptop_train import _load_data
from .p19_train import verify_study_data

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (18, 24, 30, 36)
WEIGHT_HASH = "621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56"


def quiet(d, train):
    rows = []
    seen = Counter()
    for i, m in enumerate(d["meta"]):
        if m["group"] != "ambient":
            continue
        # Within every category and original SNR, change exactly half of train.
        key = (m["category"], m["snr_db"])
        seen[key] += 1
        if train and seen[key] % 2 == 0:
            continue
        for level in ([LEVELS[len(rows) % 4]] if train else LEVELS):
            n = d["noise"][i] * 10 ** ((m["snr_db"] - level) / 20)
            y = apply_denoiser("specsub_soft", d["speech"][i] + n)
            rows.append((i, level, y, n))
    assert len(rows) == (96 if train else 256)
    return {k: np.asarray(v) for k, v in zip(("index", "level", "input", "noise"), zip(*rows))}


def events(d):
    """Paired validation probes. One 128 ms peak template per transient."""
    groups = [np.array([i for i, m in enumerate(d["meta"]) if m["group"] == g])
              for g in ("ambient", "transient")]
    rows = []
    for j, (i, t) in enumerate(zip(*groups)):
        s, b, n = d["speech"][i], d["noise"][i], d["noise"][t]
        start = int(np.clip(np.argmax(abs(n)) - 1024, 0, len(n) - 2048))
        pulse = n[start:start+2048].copy()
        pulse[:80] *= np.linspace(0, 1, 80)
        pulse[-80:] *= np.linspace(1, 0, 80)
        pos = (10000, 22000)[j % 2] - 1024
        sl = slice(pos, pos+2048)
        p = pulse * (np.linalg.norm(b[sl]) / max(np.linalg.norm(pulse), 1e-10))
        if np.linalg.norm(p) < 1e-7:
            raise ValueError("silent event or bed")
        for level in (-12, -20):
            target = p * 10 ** (level/20)
            x = s + b
            x[sl] += target
            scale = min(1., .99 / np.max(abs(x)))
            denoise = lambda a: apply_denoiser("specsub_soft", scale * a)
            rows.append((i, t, pos, level, denoise(x), denoise(s+b), target*scale, b[sl]*scale))
    return {k: np.asarray(v) for k, v in zip(
        ("index", "template", "pos", "level", "plus", "minus", "target", "bed"), zip(*rows))}


def prepare(panel, dest):
    if dest.exists():
        raise FileExistsError(dest)
    verify_study_data(panel, json.loads((ROOT/"results/metrics/laptop_s45_data.json").read_text()))
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("exp11c hash mismatch")
    train, val = [_load_data(panel, name) for name in ("train", "val")]
    for key in ("speaker", "source_file"):
        if ({m[key] for m in train["meta"]} & {m[key] for m in val["meta"]}) - {""}:
            raise ValueError(f"overlap: {key}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        modules = """__init__ b15_train b15_eval laptop_train p19_train losses
            exp9_two_stage_bgvoice audio_utils bg_voice_fx dataset denoisers
            exp3_conditions exp8_bg_voice metrics_extra models train_eval
            exp6_antispeech_recovery exp7_clean_noise""".split()
        for module in modules:
            p = ROOT/"src"/(module+".py")
            z.write(p, "src/" + p.name)
        z.write(WEIGHTS, "initial.pt")
        for split, data in (("train", train), ("val", val)):
            for suffix in (".npz", "_meta.json"):
                p = panel/"data"/(split+suffix)
                z.write(p, "data/" + p.name)
            q = quiet(data, split == "train")
            print(split, "ambient before", Counter(m["snr_db"] for m in data["meta"]
                                                  if m["group"] == "ambient"),
                  "quiet", Counter(q["level"].tolist()), flush=True)
            with z.open(f"data/{split}_quiet.npz", "w") as f:
                np.savez(f, **q)
        with z.open("data/events.npz", "w") as f:
            np.savez(f, **events(val))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("corrupt bundle")
    sha = digest(tmp)
    tmp.replace(dest)
    dest.with_suffix(".sha256").write_text(sha)
    print(dest, dest.stat().st_size, sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel", type=Path, default=ROOT/"runs/laptop_exp11c_01")
    p.add_argument("--dest", type=Path, default=ROOT/"runs/b15/bundle.zip")
    args = p.parse_args()
    prepare(args.panel, args.dest)
