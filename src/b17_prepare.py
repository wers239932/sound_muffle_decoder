"""Prepare the shared B17 training array locally. No test audio or cloud calls."""
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from .b15_prepare import ROOT, WEIGHTS, WEIGHT_HASH, digest, quiet, events
from .b17_provenance import freeze, traced_mixer
from .dataset import load_manifest
from .denoisers import apply_denoiser
from .laptop_train import _load_data
from .p19_train import verify_study_data
from .prepare_bench_v4_real import OUT_DIR, LENGTH, SNR_CHOICES, _build_pools

HOME = ROOT / "runs/b17"
COUNTS = dict(loudspeaker_voice=3333, demand_ambient=2857, esc50_events=1905, clean=1905)
FIELDS = ("denoised_specsub_soft", "speech", "noise")


def verify_artifacts(home, bundle_hash=None):
    published = json.loads((ROOT/"results/metrics/b17_dataset.json").read_text())
    if (home/"recipe.json").exists():
        if digest(home/"manifest.jsonl") != (home/"manifest.sha256").read_text().strip():
            raise ValueError("manifest changed")
        if digest(home/"train.npy") != (home/"train.sha256").read_text().strip():
            raise ValueError("train changed")
    else:
        for filename, key in (("train.npy","train_sha256"), ("manifest.jsonl","manifest_sha256")):
            if digest(home/filename) != published[key]:
                raise ValueError("published artifact mismatch "+filename)
        if bundle_hash and bundle_hash != published["local_bundle_sha256"]:
            raise ValueError("published bundle mismatch")


def generate(home=HOME):
    home.mkdir(parents=True, exist_ok=True)
    dest = home / "train.npy"
    if dest.exists():
        verify_artifacts(home)
        return
    src = OUT_DIR / "train"
    meta = json.loads((src / "meta.json").read_text())
    ids = [i for i, m in enumerate(meta) if m["class"] in COUNTS]
    counts = Counter(meta[i]["class"] for i in ids)
    if counts != dict(loudspeaker_voice=350, demand_ambient=300, esc50_events=200, clean=200):
        raise ValueError(counts)
    pools = _build_pools(load_manifest())
    for group, key in (("speech", "speaker"), ("noise", "path")):
        pool = pools["esc50" if group == "noise" else group]
        if {m[key] for m in pool["train"]} & {m[key] for m in pool["val"]}:
            raise ValueError("train/val overlap " + group)
    held = {m["speaker"] for m in pools["speech"]["val"]}
    held.update(m["speaker"] for m in json.loads((OUT_DIR/"val/meta.json").read_text()))
    held.update(m["speaker"] for m in json.loads((ROOT/"runs/laptop_exp11c_01/data/val_meta.json").read_text()))
    if held & ({meta[i]["speaker"] for i in ids} | {m["speaker"] for m in pools["speech"]["train"]}):
        raise ValueError("validation speaker in train")
    if not pools["demand"]["train"]:
        raise ValueError("missing DEMAND")
    for pool in (pools["speech"]["train"], pools["esc50"]["train"]):
        pool.sort(key=lambda m: m["path"])
    arrays = [np.load(src / (k+".npy"), mmap_mode="r") for k in FIELDS]
    plan = [(cls, j) for cls, n in COUNTS.items() for j in range(n-counts[cls])]
    np.random.default_rng(17045).shuffle(plan)
    recipe, files = freeze(home, pools, plan, ids, [src/"meta.json", *(src/(k+".npy") for k in FIELDS)])
    mix = traced_mixer(files)
    tmp = home / "partial.npy"
    shape = (10000, 3, LENGTH)
    log = home / "partial.jsonl"
    resume = tmp.exists() and log.exists()
    data = np.lib.format.open_memmap(tmp, mode="r+" if resume else "w+", dtype="float32", shape=shape)
    seen = set()
    rows = []
    if resume:
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                break
            if row["recipe"] != recipe or row["input_hash"] in seen or row["input_hash"] != hashlib.sha256(data[len(rows), 0]).hexdigest():
                raise ValueError("invalid partial provenance")
            if row["id"] != len(rows) or hashlib.sha256(data[len(rows)]).hexdigest() != row["sha256"]:
                raise ValueError("invalid partial array")
            rows.append(row)
            seen.add(row["input_hash"])
    log.write_text("".join(json.dumps(m)+"\n" for m in rows))
    with log.open("a") as f:
        for i in range(len(rows), len(data)):
            if i < len(ids):
                idx = ids[i]
                m = dict(meta[idx], cache_index=idx)
                data[i] = [a[idx] for a in arrays]
            else:
                cls, j = plan[i-len(ids)]
                for attempt in range(32):
                    seed = 17000000 + i*32 + attempt
                    rng = np.random.default_rng(seed)
                    snr = 100. if cls == "clean" else SNR_CHOICES[j%5] + rng.uniform(-1.5, 1.5)
                    d = mix(pools, "train", cls, snr, LENGTH, rng)
                    data[i] = [apply_denoiser("specsub_soft", d["noisy"]), d["speech"], d["noise"]]
                    m = dict(d["meta"], seed=seed)
                    if hashlib.sha256(data[i, 0]).hexdigest() not in seen:
                        break
            key = hashlib.sha256(data[i, 0]).hexdigest()
            if key in seen or not np.isfinite(data[i]).all():
                raise ValueError(f"duplicate or invalid scene {i}")
            seen.add(key)
            f.write(json.dumps(dict(m, id=i, recipe=recipe, input_hash=key, sha256=hashlib.sha256(data[i]).hexdigest()))+"\n")
            if (i+1)%100 == 0:
                data.flush()
                f.flush()
                print("prepared", i+1, flush=True)
    del data
    (home/"train.sha256").write_text(digest(tmp))
    (home/"manifest.sha256").write_text(digest(log))
    log.replace(home/"manifest.jsonl")
    tmp.replace(dest)


def bundle(home=HOME):
    path = home/"bundle.zip"
    if path.exists():
        actual = digest(path)
        verify_artifacts(home, actual)
        if actual != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("bundle changed")
        return
    generate(home)
    panel = ROOT/"runs/laptop_exp11c_01"
    verify_study_data(panel, json.loads((ROOT/"results/metrics/laptop_s45_data.json").read_text()))
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("exp11c hash mismatch")
    val = _load_data(panel, "val")
    tmp = path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for mod in """__init__ b17_train b15_eval laptop_train p19_train losses
            exp9_two_stage_bgvoice audio_utils bg_voice_fx dataset denoisers
            exp3_conditions exp8_bg_voice metrics_extra models train_eval
            exp6_antispeech_recovery exp7_clean_noise""".split():
            z.write(ROOT/"src"/(mod+".py"), "src/"+mod+".py")
        z.write(home/"train.npy", "train.npy")
        z.write(home/"manifest.jsonl", "manifest.jsonl")
        z.write(WEIGHTS, "initial.pt")
        for name in ("val.npz", "val_meta.json"):
            z.write(panel/"data"/name, "data/"+name)
        for name, data in (("val_quiet", quiet(val, False)), ("events", events(val))):
            with z.open("data/"+name+".npz", "w") as f:
                np.savez(f, **data)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError("corrupt bundle")
    path.with_suffix(".sha256").write_text(digest(tmp))
    tmp.replace(path)
    print(path, path.stat().st_size)


if __name__ == "__main__":
    bundle()
