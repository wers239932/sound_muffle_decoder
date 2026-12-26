"""Read-only inventory of B17 sources and held-out inputs. CPU only.

Run from repository root: python -m src.b17_data_audit > audit.json
Counts paths and speaker identifiers, not acoustic similarity or missing provenance.
"""
import contextlib
from collections import Counter
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np

from .dataset import ROOT, load_manifest
from .prepare_bench_v4_real import _build_pools


def values(items, key):
    return {str(x[key]) for x in items if x.get(key) is not None}


def overlap(groups):
    return {f"{a}_{b}": len(groups[a] & groups[b]) for a, b in
            (("train", "val"), ("train", "test"), ("val", "test"))}


def main():
    manifest = load_manifest()
    with contextlib.redirect_stdout(io.StringIO()):
        pools = _build_pools(manifest)
    rows = [json.loads(line) for line in (ROOT / "runs/b17/manifest.jsonl").read_text(encoding="utf8").splitlines()]
    result = {"train_rows": len(rows), "class_counts": dict(Counter(r["class"] for r in rows)),
              "train_foreground_speakers": len(values(rows, "speaker")),
              "unique_train_input_hashes": len(values(rows, "input_hash")), "pools": {}}
    for name in ("speech", "esc50", "demand"):
        group = pools[name]
        stats = {}
        for split in ("train", "val", "test"):
            paths = [Path(m["path"]) for m in group[split]]
            stats[split] = {"rows": len(paths), "unique_paths": len(set(paths)),
                            "missing_paths": sum(not p.is_file() for p in paths),
                            "unique_speakers": len(values(group[split], "speaker")),
                            "unique_scenes": len(values(group[split], "scene"))}
        stats["path_overlaps"] = overlap({s: values(group[s], "path") for s in ("train", "val", "test")})
        if name == "speech":
            stats["speaker_overlaps"] = overlap({s: values(group[s], "speaker") for s in ("train", "val", "test")})
            # LibriSpeech numerical IDs are comparable even when corpus prefixes differ.
            stats["speaker_suffix_overlaps"] = overlap({s: {x.rsplit("_", 1)[-1] for x in values(group[s], "speaker")} for s in ("train", "val", "test")})
        if name == "demand":
            stats["scene_overlaps"] = overlap({s: values(group[s], "scene") for s in ("train", "val", "test")})
        result["pools"][name] = stats
    rir = {s: {p for group in pools["rirs"][s].values() for p in group} for s in ("train", "val", "test")}
    result["rirs"] = {"counts": {s: len(v) for s, v in rir.items()}, "path_overlaps": overlap(rir),
                      "missing_paths": {s: sum(not Path(p).is_file() for p in v) for s, v in rir.items()}}
    train_sp = values(rows, "speaker")
    train_hash = values(rows, "input_hash")
    panels = {"v4_val": (ROOT/"data/cache/bench_v4_real/val/meta.json", ROOT/"data/cache/bench_v4_real/val/denoised_specsub_soft.npy"),
              "v4_test": (ROOT/"data/cache/bench_v4_real/test/meta.json", ROOT/"data/cache/bench_v4_real/test/denoised_specsub_soft.npy"),
              "b17_val": (ROOT/"runs/laptop_exp11c_01/data/val_meta.json", ROOT/"runs/laptop_exp11c_01/data/val.npz")}
    result["panels"] = {}
    for name, (meta_path, data_path) in panels.items():
        meta = json.loads(meta_path.read_text(encoding="utf8"))
        obj = np.load(data_path, mmap_mode="r", allow_pickle=False)
        data = obj["input"] if data_path.suffix == ".npz" else obj
        hashes = {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in data}
        result["panels"][name] = {"rows": len(meta), "speakers": len(values(meta, "speaker")),
            "foreground_speaker_overlap": len(train_sp & values(meta, "speaker")),
            "identical_input_hash_overlap": len(train_hash & hashes), "unique_input_hashes": len(hashes)}
        if hasattr(obj, "close"):
            obj.close()
    result["free_bytes"] = shutil.disk_usage(ROOT).free
    result["estimated_float32_array_bytes"] = {str(n): n*3*32000*4+128 for n in (30000, 50000)}
    result["known_limitations"] = ["Existing B17 rows do not trace every original source or crop; path splits do not prove absence of identical recordings under different names.",
        "Input hashes cover only the listed panels and exact float32 byte equality, not acoustic similarity.",
        "Current B17 generator and training controller fix 10000 rows and class counts; larger datasets require code changes and a separate frozen recipe."]
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
