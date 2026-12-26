"""Extend the frozen B17 set by 20,000 mixtures in an isolated directory.

Usage: python -u -m src.b17_windows_expand
Resume after interruption with the same command and unchanged source files.
"""
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .b17_prepare import COUNTS, FIELDS, HOME as ORIGINAL, verify_artifacts
from .b17_provenance import freeze, traced_mixer
from .dataset import load_manifest
from .denoisers import apply_denoiser
from .prepare_bench_v4_real import LENGTH, OUT_DIR, ROOT, SNR_CHOICES, _build_pools

HOME = ROOT / "runs/b17_windows_30k"
EXTRA_COUNTS = {k: 2 * v for k, v in COUNTS.items()}
EXTRA_N = sum(EXTRA_COUNTS.values())


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def generate():
    HOME.mkdir(parents=True, exist_ok=True)
    marker = HOME / "complete.json"
    if marker.exists():
        print("existing dataset marked complete; verifying", flush=True)
    print("verifying original published B17 arrays", flush=True)
    verify_artifacts(ORIGINAL)
    src = OUT_DIR / "train"
    meta = json.loads((src / "meta.json").read_text(encoding="utf8"))
    ids = [i for i, m in enumerate(meta) if m["class"] in COUNTS]
    if len(ids) != 1050:
        raise ValueError("unexpected original cached examples")
    pools = _build_pools(load_manifest())
    for key in ("speech", "esc50"):
        pools[key]["train"].sort(key=lambda x: x["path"])
    for key, field in (("speech", "speaker"), ("esc50", "path"), ("demand", "path")):
        group = pools[key]
        if {x[field] for x in group["train"]} & {x[field] for x in group["val"] + group["test"]}:
            raise ValueError("split leakage " + key)
    original_rows = [json.loads(x) for x in (ORIGINAL / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    if len(original_rows) != 10000 or Counter(x["class"] for x in original_rows) != Counter(COUNTS):
        raise ValueError("unexpected B17 source manifest")
    seen = {x["input_hash"] for x in original_rows}
    if len(seen) != 10000:
        raise ValueError("duplicate original input")
    counts0 = Counter(meta[i]["class"] for i in ids)
    # Continue SNR positions following the 10k recipe for each class.
    plan = [(cls, j) for cls, n in EXTRA_COUNTS.items()
            for j in range(COUNTS[cls] - counts0[cls], COUNTS[cls] - counts0[cls] + n)]
    np.random.default_rng(17046).shuffle(plan)
    print("freezing sources, versions and plan", flush=True)
    cache = [ORIGINAL / "train.npy", ORIGINAL / "manifest.jsonl", src / "meta.json",
             *(src / (k + ".npy") for k in FIELDS), Path(__file__)]
    recipe, files = freeze(HOME, pools, plan, ids, cache)
    mixer = traced_mixer(files)
    array_path, log_path = HOME / "extra.npy", HOME / "extra.jsonl"
    if array_path.exists() != log_path.exists():
        raise ValueError("incomplete pair of dataset files")
    if not array_path.exists():
        data = np.lib.format.open_memmap(array_path, mode="w+", dtype="float32", shape=(EXTRA_N, 3, LENGTH))
        log_path.touch(exist_ok=False)
    else:
        data = np.load(array_path, mmap_mode="r+")
        if data.shape != (EXTRA_N, 3, LENGTH) or data.dtype != np.float32:
            raise ValueError("unexpected extra array")
    # An interrupted write may leave a final incomplete JSON line; only a full,
    # flushed entry whose array bytes verify counts as committed.
    valid = []
    with log_path.open("rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw)
            j = len(valid)
            if j >= EXTRA_N or row["id"] != 10000+j or row["recipe"] != recipe:
                raise ValueError("invalid generation log identity")
            if row["input_hash"] in seen or row["input_hash"] != sha(data[j, 0]) or row["sha256"] != sha(data[j]):
                raise ValueError("corrupt or duplicate committed row")
            valid.append(raw)
            seen.add(row["input_hash"])
    with log_path.open("wb") as f:
        f.writelines(valid)
        f.flush()
        os.fsync(f.fileno())
    if marker.exists() and len(valid) != EXTRA_N:
        raise ValueError("complete marker with incomplete data")
    print("generation start", len(valid), "of", EXTRA_N, flush=True)
    with log_path.open("ab") as f:
        for j in range(len(valid), EXTRA_N):
            cls, snr_index = plan[j]
            row_id = j + 10000
            for attempt in range(32):
                seed = 17000000 + row_id * 32 + attempt
                rng = np.random.default_rng(seed)
                snr = 100. if cls == "clean" else SNR_CHOICES[snr_index % 5] + rng.uniform(-1.5, 1.5)
                d = mixer(pools, "train", cls, snr, LENGTH, rng)
                values = np.stack([apply_denoiser("specsub_soft", d["noisy"]), d["speech"], d["noise"]])
                input_hash = sha(values[0])
                if input_hash not in seen and np.isfinite(values).all():
                    break
            else:
                raise ValueError("cannot generate unique finite sample")
            data[j] = values
            data.flush()
            row = dict(d["meta"], seed=seed, id=row_id, recipe=recipe, input_hash=input_hash, sha256=sha(values))
            f.write((json.dumps(row, ensure_ascii=True) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            seen.add(input_hash)
            if (j+1) % 25 == 0:
                print("generated", j+1, "of", EXTRA_N, "at", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    result = dict(recipe=recipe, original_count=10000, extra_count=EXTRA_N, counts=EXTRA_COUNTS,
                  original_train_sha256=files[str(ORIGINAL / "train.npy")],
                  original_manifest_sha256=files[str(ORIGINAL / "manifest.jsonl")],
                  extra_array_sha256=hash_file(array_path), extra_manifest_sha256=hash_file(log_path))
    temp = HOME / "complete.tmp"
    temp.write_text(json.dumps(result, indent=2), encoding="utf8")
    os.replace(temp, marker)
    print("generation complete", flush=True)
    return result


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    generate()
