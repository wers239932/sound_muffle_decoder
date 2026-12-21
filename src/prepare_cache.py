"""Pre-generate shared train/val/test mixtures (float32) and run each denoiser once.

Saving identical underlying (noisy, speech, noise) mixtures across all denoisers ensures:
  - Fair paired comparison across denoisers
  - Exact N x N cross-denoiser transfer evaluation
  - Fast multi-epoch PyTorch CPU training with zero quantization loss (float32)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .audio_utils import SR
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser, get_available_denoisers

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache" / "bench_v1"

DEFAULT_LENGTH = 2 * SR  # 2.0 s @ 16 kHz = 32000 samples (251 STFT frames)
SNR_CHOICES = [-5.0, 0.0, 5.0, 10.0, 15.0]


def generate_base_split(
    manifest: dict,
    split: str,
    n_per_class: int,
    seed: int,
    length: int = DEFAULT_LENGTH,
    speech_mode: str = "natural",
) -> None:
    out_dir = CACHE_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and (out_dir / "noisy.npy").exists():
        print(f"[skip base] {split} already exists")
        return

    rng = np.random.default_rng(seed)
    classes = manifest["classes"]
    total = n_per_class * len(classes)
    noisy_arr = np.zeros((total, length), dtype=np.float32)
    speech_arr = np.zeros((total, length), dtype=np.float32)
    noise_arr = np.zeros((total, length), dtype=np.float32)
    metas = []

    idx = 0
    for ci, cls in enumerate(classes):
        for k in tqdm(range(n_per_class), desc=f"mix {split}/{cls}", leave=False):
            # Stratified SNR coverage per class
            snr_db = float(SNR_CHOICES[k % len(SNR_CHOICES)] + rng.uniform(-1.5, 1.5))
            if cls == "clean":
                snr_db = 100.0
            m = make_mixture(
                manifest,
                split=split,
                length=length,
                snr_db=snr_db,
                rng=rng,
                speech_mode=speech_mode,
                force_class=cls,
            )
            noisy_arr[idx] = m["noisy"]
            speech_arr[idx] = m["speech"]
            noise_arr[idx] = m["noise"]
            meta = dict(m["meta"])
            meta["class_idx"] = ci
            meta["index"] = idx
            metas.append(meta)
            idx += 1

    # Shuffle order deterministically so batches are balanced
    perm = rng.permutation(total)
    noisy_arr = noisy_arr[perm]
    speech_arr = speech_arr[perm]
    noise_arr = noise_arr[perm]
    metas = [metas[p] for p in perm]
    for i, m in enumerate(metas):
        m["index"] = i

    np.save(out_dir / "noisy.npy", noisy_arr)
    np.save(out_dir / "speech.npy", speech_arr)
    np.save(out_dir / "noise.npy", noise_arr)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metas, f)
    print(f"[saved base] {split}: {total} clips ({noisy_arr.nbytes / 1e6:.1f} MB per array)")


def apply_denoiser_to_split(split: str, dname: str) -> None:
    split_dir = CACHE_DIR / split
    out_path = split_dir / f"denoised_{dname}.npy"
    if out_path.exists():
        print(f"[skip denoise] {split}/{dname}")
        return
    noisy = np.load(split_dir / "noisy.npy")
    out = np.zeros_like(noisy, dtype=np.float32)
    t0 = time.time()
    if dname == "dns64":
        import torch
        from .denoisers import _load_dns64

        model = _load_dns64()
        bs = 16
        with torch.no_grad():
            for s in tqdm(range(0, len(noisy), bs), desc=f"denoise {split}/{dname}", leave=False):
                xb = torch.from_numpy(noisy[s : s + bs]).unsqueeze(1).float()
                yb = model(xb).squeeze(1).cpu().numpy().astype(np.float32)
                out[s : s + bs] = yb[:, : noisy.shape[1]]
    elif dname in ("rnnoise", "deepfilternet", "noisereduce_stat", "noisereduce_nonstat"):
        from concurrent.futures import ThreadPoolExecutor

        def _one(idx: int) -> tuple[int, np.ndarray]:
            return idx, apply_denoiser(dname, noisy[idx])

        n_workers = 4 if dname in ("rnnoise", "deepfilternet") else 4
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            for idx, y in tqdm(ex.map(_one, range(len(noisy))), total=len(noisy), desc=f"denoise {split}/{dname}", leave=False):
                out[idx] = y
    else:
        for i in tqdm(range(len(noisy)), desc=f"denoise {split}/{dname}", leave=False):
            out[i] = apply_denoiser(dname, noisy[i])
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(out_path, out)
    print(f"[saved denoise] {split}/{dname}: {len(out)} clips in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=150)  # 1500 total
    parser.add_argument("--val-per-class", type=int, default=25)     # 250 total
    parser.add_argument("--test-per-class", type=int, default=30)    # 300 total
    parser.add_argument("--denoisers", nargs="*", default=None)
    args = parser.parse_args()

    manifest = load_manifest()
    generate_base_split(manifest, "train", args.train_per_class, seed=1001)
    generate_base_split(manifest, "val", args.val_per_class, seed=2002)
    generate_base_split(manifest, "test", args.test_per_class, seed=3003)

    avail = list(get_available_denoisers().keys())
    targets = args.denoisers if args.denoisers else avail
    print(f"Applying denoisers: {targets} (available: {avail})")
    for dname in targets:
        if dname not in avail and dname not in ("specsub_phase_rand", "noisereduce_stat_100"):
            print(f"[warn] Skipping unavailable denoiser: {dname}")
            continue
        for sp in ["train", "val", "test"]:
            apply_denoiser_to_split(sp, dname)


if __name__ == "__main__":
    main()
