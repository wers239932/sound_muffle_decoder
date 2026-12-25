"""Phase 13. One foreground speaker and a single environmental source."""

import json
from pathlib import Path

import numpy as np

from .audio_utils import mix_at_active_snr, rms
from .dataset import load_manifest, read_audio_16k
from .denoisers import apply_denoiser
from .prepare_bench_v4_real import OUT_DIR

GROUPS = {
    "ambient": "rain wind sea_waves crackling_fire engine vacuum_cleaner washing_machine airplane",
    "transient": "can_opening door_wood_knock glass_breaking mouse_click clock_tick keyboard_typing fireworks water_drops",
    "varying": "car_horn siren train helicopter hand_saw chainsaw church_bells pouring_water",
}


def build(split, denoiser, seed=None):
    """Build the fixed mixture set. `seed` overrides the default train seed 1301
    (epoch-varying mixtures for phase 14); val is always 1302 regardless of `seed`."""
    if split not in ("train", "val"):
        raise ValueError(split)
    train = split == "train"
    if train and seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng(1301 if train else 1302)
    folder = OUT_DIR / split
    # Only the isolated foreground stem is reused. No v4 background enters the mix.
    speech = np.load(folder / "speech.npy", mmap_mode="r")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    sources = load_manifest()["noise"][split]
    count = 24 if train else 8
    pool = [
        i
        for i, m in enumerate(meta)
        if m["class"] in ("esc50_events", "demand_ambient", "clean")
        and rms(speech[i]) > 1e-5
    ]
    if not pool:
        raise ValueError("No valid foreground")
    indices = iter(
        np.concatenate(
            [rng.permutation(pool) for _ in range(30 * count // len(pool) + 1)]
        )
    )
    rows, inputs, voices, targets = [], [], [], []

    def append(group, category, source, noise, snr, clean_slot=None):
        i = int(next(indices))
        x, s, n = mix_at_active_snr(speech[i], noise, snr)
        y = apply_denoiser(denoiser, x)
        if y.shape != s.shape or not np.isfinite([s, n, y]).all():
            raise ValueError((i, source))
        inputs.append(y)
        voices.append(s)
        targets.append(n)
        rows.append(
            dict(
                scene_id=f"normal-v1/{split}/{source or f'clean-{clean_slot}'}/fg-{i}",
                group=group,
                category=category,
                source_file=source,
                speaker=meta[i]["speaker"],
                fg_index=i,
                snr_db=snr,
                **{"class": "clean" if group == "clean" else "esc50_events"},
            )
        )

    length = speech.shape[1]
    for group, cats in GROUPS.items():
        for cat in cats.split():
            files = sorted(
                (
                    Path(m["path"])
                    for m in sources
                    if m["category"] == cat
                    and int(m["fold"]) in ((1, 2, 3) if train else (4,))
                ),
                key=lambda p: p.name,
            )
            if len(set(files)) != count:
                raise ValueError((split, cat, len(set(files))))
            levels = rng.permutation(np.tile([0, 3, 6, 12], count // 4))
            for path, snr in zip(files, levels):
                z = read_audio_16k(str(path))
                if len(z) < length:
                    raise ValueError(path)
                # Include the peak even for a single short impact.
                peak = int(np.argmax(np.abs(z)))
                start = int(
                    np.clip(
                        peak - rng.integers(length // 4, 3 * length // 4),
                        0,
                        len(z) - length,
                    )
                )
                crop = z[start : start + length]
                if rms(crop, eps=0.0) <= 1e-6:
                    raise ValueError(f"Empty event: {path}")
                append(group, cat, path.name, crop, float(snr))
    for slot in range(6 * count):
        append("clean", "clean", "", np.zeros(length, dtype=np.float32), 100.0, slot)
    print(split, len(rows), "clips", flush=True)
    return dict(
        input=np.stack(inputs),
        speech=np.stack(voices),
        noise=np.stack(targets),
        meta=rows,
    )
