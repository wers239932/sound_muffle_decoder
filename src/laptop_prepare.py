"""Prepare a self-contained CPU experiment without reading the test split."""

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from .noise_only import build
from .p18_panel_guard import validation_panel


SOURCE = Path(__file__).resolve().parent
WEIGHTS = SOURCE.parent / "results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(root):
    paths = [*root.glob("src/*.py"), *root.glob("data/*"), root / "baseline.csv"]
    return dict(
        files={p.relative_to(root).as_posix(): digest(p) for p in sorted(paths)},
        python=platform.python_version(), torch=str(torch.__version__),
        numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
    )


def verify(root):
    root = Path(root).resolve()
    if SOURCE != root / "src":
        raise ValueError("Run from the frozen experiment directory")
    frozen = json.loads((root / "frozen.json").read_text(encoding="utf-8"))
    if frozen["provenance"] != provenance(root):
        raise ValueError("Frozen source, data, baseline or runtime changed")
    print("Frozen files and runtime OK", flush=True)


def write_data(folder):
    folder.mkdir()
    val = build("val", "specsub_soft")
    train = build("train", "specsub_soft")
    for field in ("speaker", "source_file"):
        common = {m[field] for m in train["meta"]} & {m[field] for m in val["meta"]}
        if common - {""}:
            raise ValueError(f"Overlapping train and val {field}")
    for name, data, n in (("train", train, 720), ("val", val, 240)):
        if len(data["meta"]) != n:
            raise ValueError(f"Unexpected {name} size")
        panel = validation_panel(data)
        if name == "val":
            panel.to_csv(folder / "panel.csv", index=False)
        (folder / f"{name}_meta.json").write_text(json.dumps(data["meta"]), encoding="utf-8")
        np.savez(folder / f"{name}.npz", **{k: data[k] for k in ("input", "speech", "noise")})
    return val


def prepare(root, threads):
    from .exp9_two_stage_bgvoice import load_phase9_ckpt
    from .laptop_eval import evaluate

    torch.set_num_threads(threads)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(f"Already exists: {root}. Resume from the frozen directory.")
    if shutil.disk_usage(root.parent).free < 4 * 1024**3:
        raise OSError("Less than 4 GiB free")
    model, arch, _ = load_phase9_ckpt(WEIGHTS)
    root.mkdir()
    (root / "src").mkdir()
    for path in SOURCE.glob("*.py"):
        shutil.copyfile(path, root / "src" / path.name)
    val = write_data(root / "data")
    evaluate(model, arch, val, root / "baseline.csv")
    if {p.name: digest(p) for p in SOURCE.glob("*.py")} != {
        p.name: digest(p) for p in (root / "src").glob("*.py")
    }:
        raise RuntimeError("Source changed during preparation")
    record = dict(provenance=provenance(root), exp11c_sha256=digest(WEIGHTS),
                  denoiser="specsub_soft", train_seed=1301, val_seed=1302)
    (root / "frozen.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Prepared", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.root)
    else:
        prepare(args.root.resolve(), args.threads)
