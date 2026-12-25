"""Phase 19 training entry points. Each command selects exactly one study."""

import argparse
import time
import math
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "confirm": ("R1", "R2", "R3"),
    "init": ("scratch", "exp11c"),
    "mixtures": ("fixed", "refresh"),
    "width": ("ch14", "ch20"),
}
MODES = {"R1": "legacy", "R2": "residual", "R3": "off"}


def study(root):
    path = Path(root) / "data" / "experiment.json"
    if not path.exists():
        return {"job": "confirm", "mode": "legacy"}
    return json.loads(path.read_text(encoding="utf8"))


def arms(root):
    return GROUPS[study(root)["job"]]


def mixture_seed(epoch):
    return 1301 if epoch == 1 else 190000 + epoch


def prepare_study(root, spec, threads):
    import numpy as np
    from .laptop_prepare import prepare, digest, provenance, WEIGHTS
    from .noise_only import build
    from .p18_panel_guard import validation_panel

    if spec["job"] == "mixtures" and shutil.disk_usage(ROOT).free < 11 * 1024**3:
        raise OSError("Mixture study requires 11 GiB free")
    prepare(root, threads)
    path = root / "frozen.json"
    frozen = json.loads(path.read_text())
    if spec["job"] == "init":
        shutil.copyfile(WEIGHTS, root / "initial.pt")
        if digest(root / "initial.pt") != frozen["exp11c_sha256"]:
            raise ValueError("exp11c changed")
    if spec["job"] == "mixtures":
        val = json.loads((root / "data/val_meta.json").read_text())
        folder = root / "refresh"
        folder.mkdir()
        hashes = {}
        for epoch in range(2, 25):
            data = build("train", "specsub_soft", seed=mixture_seed(epoch))
            validation_panel(data)
            if len(data["meta"]) != 720:
                raise ValueError("Unexpected train size")
            for key in ("source_file", "speaker"):
                if ({m[key] for m in data["meta"]} & {m[key] for m in val}) - {""}:
                    raise ValueError(f"Validation overlap: {key}")
            dest = folder / f"{epoch}.npz"
            np.savez(dest, **{k: data[k] for k in ("input", "speech", "noise")},
                     metadata=json.dumps(data["meta"]))
            hashes[str(epoch)] = digest(dest)
            print("Prepared train epoch", epoch, flush=True)
        frozen["mixtures"] = hashes
    (root / "data/experiment.json").write_text(json.dumps(spec), encoding="utf8")
    frozen["provenance"] = provenance(root)
    path.write_text(json.dumps(frozen, indent=2), encoding="utf8")


def data_fingerprints(root):
    """Canonical waveform bytes and ordered metadata, independent of NPZ and text encoding."""
    from .laptop_train import _load_data
    import numpy as np
    result = {}
    for split in ("train", "val"):
        data = _load_data(root, split)
        for key in ("input", "speech", "noise"):
            arr = np.ascontiguousarray(data[key], dtype="<f4")
            h = hashlib.sha256(str(arr.shape).encode())
            h.update(arr.view(np.uint8))
            result[f"{split}/{key}"] = h.hexdigest()
        meta = json.dumps(data["meta"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        result[f"{split}/meta"] = hashlib.sha256(meta.encode()).hexdigest()
    return result


def verify_study_data(root, expected):
    actual = data_fingerprints(root)
    if actual != expected:
        raise ValueError(f"Pilot data differs: {[k for k in actual if actual[k] != expected.get(k)]}")
    import pandas as pd
    from .p18_panel_guard import validate_panel
    panel = pd.read_csv(root / "data/panel.csv", float_precision="round_trip")
    base = pd.read_csv(ROOT / "results/metrics/laptop_s45_baseline.csv", float_precision="round_trip")
    validate_panel(panel, base)


def windows(job, seed, mode, threads, hours):
    spec = dict(job=job, mode=mode, seed=seed, protocol="clean-v1")
    label = f"p19_{job}_{mode}_s{seed}"
    root = ROOT / "runs" / (label + "_clean_v1")
    if not root.exists():
        prepare_study(root, spec, threads)
    if study(root) != spec:
        raise ValueError(f"Incomplete or different experiment in {root}")
    frozen = json.loads((root / "frozen.json").read_text())
    pilot = json.loads((ROOT / "results/metrics/laptop_s45_frozen.json").read_text())
    if frozen["exp11c_sha256"] != pilot["exp11c_sha256"]:
        raise ValueError("Pilot baseline differs")
    verify_study_data(root, json.loads((ROOT / "results/metrics/laptop_s45_data.json").read_text()))
    subprocess.run([sys.executable, "-u", "-m", "src.laptop_queue", "--root", ".",
                    "--seed", str(seed), "--threads", str(threads), "--epochs", "24",
                    "--hours", str(hours)], cwd=root, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONUTF8="1"))
    status = json.loads((root / "queue_status.json").read_text())
    if status["state"] != "complete":
        raise SystemExit(f"Queue {status['state']}, stopping series")
    shutil.copyfile(root / "summary.csv", ROOT / "results/metrics" / f"{label}_summary.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=[*GROUPS, "t09", "t03", "r06"])
    p.add_argument("--seed", type=int)
    p.add_argument("--mode", choices=list(MODES.values()))
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--hours", type=float, default=4)
    p.add_argument("--plan", action="store_true", help="Print jobs without preparing or training")
    a = p.parse_args()
    if a.threads < 1 or not math.isfinite(a.hours) or a.hours <= 0:
        p.error("Invalid budget")
    if a.job in ("init", "mixtures", "width"):
        if not a.mode:
            p.error("Specify the selected --mode legacy/residual/off")
    elif a.mode:
        p.error("This job has fixed loss modes")
    defaults = {"confirm": (46, 47), "t09": (48, 49, 50), "t03": (48,), "r06": (48,)}
    allowed = defaults.get(a.job, (45, 46, 47))
    if a.seed is not None and a.seed not in allowed:
        p.error(f"Allowed seeds: {allowed}")
    seeds = (a.seed,) if a.seed is not None else defaults.get(a.job, (45,))
    deadline = time.time() + 3600 * a.hours
    for seed in seeds:
        print(a.job, seed, GROUPS.get(a.job, "control + experimental"), a.mode or "", flush=True)
        if a.plan:
            continue
        if a.job in GROUPS:
            windows(a.job, seed, a.mode or "legacy", a.threads, a.hours)
        elif time.time() >= deadline:
            raise TimeoutError("Mac series budget exhausted")
        elif a.job == "t09":
            from .p18_wfamily import cmd_repeat
            cmd_repeat(seed, threads=a.threads, deadline=deadline)
        elif a.job == "t03":
            from .p18_train import cmd_t03, cmd_t03_eval
            cmd_t03(threads=a.threads, deadline=deadline)
            cmd_t03_eval(threads=a.threads)
        else:
            from .p18_r06 import cmd_run
            cmd_run(threads=a.threads, deadline=deadline)


if __name__ == "__main__":
    main()
