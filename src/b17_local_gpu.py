"""Independent B17 seed 45 run. Never reuse the Colab output directory."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = ROOT / "runs/b17/bundle.zip"
    if not archive.is_file():
        raise SystemExit(f"Missing B17 dataset: {archive}")
    expected = json.loads((ROOT / "results/metrics/b17_dataset.json").read_text())
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected["local_bundle_sha256"]:
        raise SystemExit("B17 bundle SHA-256 mismatch")

    from .b17_train import run, torch
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    home = ROOT / "runs/b17_local_gpu/s45"
    shared = home / "inputs"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("data/") or name in ("initial.pt", "train.npy"):
                z.extract(name, shared)
    for arm in "ABCD":
        folder = home / arm
        for source in shared.rglob("*"):
            if source.is_file():
                target = folder / source.relative_to(shared)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.hardlink_to(source)
                elif not target.samefile(source):
                    raise ValueError(f"Unexpected input {target}")
        state = folder / "out/state.pt"
        start = 0
        if not state.exists() and any(folder.glob("step-*")):
            raise RuntimeError(f"Missing state in {folder}, inspect saved blocks")
        if state.exists():
            ck = torch.load(state, map_location="cpu", weights_only=True)
            start = ck["step"]
            if (ck["config"]["arm"] != arm or ck["config"]["bundle"] != digest
                    or not 0 < start <= 1250 or len(ck["history"]) != start):
                raise ValueError("Wrong local checkpoint")
        for step in range(start, 1250, 25):
            print(arm, step, flush=True)
            end = min(step + 25, 1250)
            run(folder, arm, 45, step, end, 1250, digest)
            checkpoint = folder / f"step-{end:06}.zip"
            (folder / "block.zip").replace(checkpoint)
            (folder / "block.sha256").replace(checkpoint.with_suffix(".sha256"))


if __name__ == "__main__":
    main()
