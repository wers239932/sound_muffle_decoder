"""Download LibriSpeech (dev-clean, test-clean) and ESC-50, and build disjoint manifests."""

from __future__ import annotations

import csv
import json
import os
import random
import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
MODELS_DIR = ROOT / "data" / "models"

URLS = {
    "dev-clean.tar.gz": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean.tar.gz": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "ESC-50-master.zip": "https://github.com/karolpiczak/ESC-50/archive/master.zip",
}

NSNET2_URLS = [
    ("nsnet2-20ms-baseline.onnx", "https://github.com/microsoft/DNS-Challenge/raw/master/NSNet2-baseline/nsnet2-20ms-baseline.onnx"),
    ("nsnet2-20ms-48k-baseline.onnx", "https://github.com/microsoft/DNS-Challenge/raw/master/NSNet2-baseline/nsnet2-20ms-48k-baseline.onnx"),
]

# Semantic + acoustic grouping for ESC-50 classes (50 classes -> 6 groups; + synthetic_stat + synthetic_tonal + babble + clean)
ESC50_GROUP = {
    # Stationary / broadband continuous environmental & machine noise
    "rain": "env_broadband",
    "sea_waves": "env_broadband",
    "wind": "env_broadband",
    "pouring_water": "env_broadband",
    "crackling_fire": "env_broadband",
    "thunderstorm": "env_broadband",
    "toilet_flush": "env_broadband",
    "washing_machine": "env_broadband",
    "vacuum_cleaner": "env_broadband",
    "water_drops": "transient_impulse",
    # Vehicle / tonal continuous / motor
    "helicopter": "urban_motor",
    "chainsaw": "urban_motor",
    "engine": "urban_motor",
    "train": "urban_motor",
    "airplane": "urban_motor",
    "hand_saw": "urban_motor",
    # Alarms / sirens / tonal alerts
    "siren": "alarm_tonal",
    "car_horn": "alarm_tonal",
    "church_bells": "alarm_tonal",
    "clock_alarm": "alarm_tonal",
    # Transients / clicks / impacts
    "door_wood_knock": "transient_impulse",
    "mouse_click": "transient_impulse",
    "keyboard_typing": "transient_impulse",
    "door_wood_creaks": "transient_impulse",
    "can_opening": "transient_impulse",
    "clock_tick": "transient_impulse",
    "glass_breaking": "transient_impulse",
    "footsteps": "transient_impulse",
    "fireworks": "transient_impulse",
    "clapping": "transient_impulse",
    # Animals & insects
    "dog": "animal",
    "rooster": "animal",
    "pig": "animal",
    "cow": "animal",
    "frog": "animal",
    "cat": "animal",
    "hen": "animal",
    "insects": "animal",
    "sheep": "animal",
    "crow": "animal",
    "crickets": "animal",
    "chirping_birds": "animal",
    # Human non-verbal sounds
    "crying_baby": "human_nonverbal",
    "sneezing": "human_nonverbal",
    "breathing": "human_nonverbal",
    "coughing": "human_nonverbal",
    "laughing": "human_nonverbal",
    "brushing_teeth": "human_nonverbal",
    "snoring": "human_nonverbal",
    "drinking_sipping": "human_nonverbal",
}

STATIONARY_CLASSES = {
    "rain", "sea_waves", "wind", "washing_machine", "vacuum_cleaner",
    "engine", "airplane", "helicopter", "train", "insects", "crickets",
    "white", "pink", "brown", "fan", "hum",
}


def download_file(url: str, dest: Path, retries: int = 5) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[skip] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with requests.get(url, stream=True, timeout=180, allow_redirects=True, headers=headers) as r:
                if r.status_code == 416:
                    # Already complete
                    tmp.replace(dest)
                    return True
                r.raise_for_status()
                if r.status_code == 206:
                    mode = "ab"
                    total = existing + int(r.headers.get("content-length", 0))
                else:
                    mode = "wb"
                    existing = 0
                    total = int(r.headers.get("content-length", 0))
                done = existing
                next_log = done + 25 * 1024 * 1024
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            done += len(chunk)
                            if total > 0 and done >= next_log:
                                print(f"  {dest.name}: {done / 1e6:.1f}/{total / 1e6:.1f} MB ({100*done/total:.0f}%)", flush=True)
                                next_log = done + 25 * 1024 * 1024
            if total == 0 or done >= total:
                tmp.replace(dest)
                print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
                return True
        except Exception as e:
            print(f"[warn] attempt {attempt}/{retries} failed for {url}: {e}", flush=True)
            import time as _t
            _t.sleep(3)
    return False


def extract_archives() -> None:
    for name in ["dev-clean.tar.gz", "test-clean.tar.gz"]:
        arc = RAW_DIR / name
        marker = RAW_DIR / "LibriSpeech" / name.replace(".tar.gz", "")
        if marker.exists():
            print(f"[skip extract] {marker}")
            continue
        if arc.exists():
            print(f"[extract] {arc.name} ...")
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(RAW_DIR)

    esc_zip = RAW_DIR / "ESC-50-master.zip"
    esc_dir = RAW_DIR / "ESC-50-master"
    if not (esc_dir / "meta" / "esc50.csv").exists() and esc_zip.exists():
        print(f"[extract] {esc_zip.name} ...")
        with zipfile.ZipFile(esc_zip, "r") as zf:
            zf.extractall(RAW_DIR)


def build_manifest() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 1. LibriSpeech speaker-disjoint splits
    libri_root = RAW_DIR / "LibriSpeech"
    speaker_files: dict[str, list[str]] = {}
    for subset in ["dev-clean", "test-clean"]:
        sub_dir = libri_root / subset
        if not sub_dir.exists():
            raise FileNotFoundError(f"Missing {sub_dir}")
        for spk_dir in sorted(sub_dir.iterdir()):
            if not spk_dir.is_dir():
                continue
            spk_id = f"{subset}_{spk_dir.name}"
            flacs = sorted(str(p.resolve()) for p in spk_dir.rglob("*.flac"))
            if flacs:
                speaker_files[spk_id] = flacs

    spk_ids = sorted(speaker_files.keys())
    rng = random.Random(42)
    rng.shuffle(spk_ids)
    # 80 speakers total -> 60 train, 8 val, 12 test
    n_total = len(spk_ids)
    n_train = int(round(n_total * 0.75))
    n_val = int(round(n_total * 0.10))
    speech_splits = {
        "train": [],
        "val": [],
        "test": [],
    }
    split_speakers = {
        "train": sorted(spk_ids[:n_train]),
        "val": sorted(spk_ids[n_train : n_train + n_val]),
        "test": sorted(spk_ids[n_train + n_val :]),
    }
    # Separate a small pool of speakers within each split for babble vs target speech
    # Actually keeping target speakers and babble speakers distinct per clip is enough,
    # even better: mark each item with speaker id so babble never uses same speaker as target!
    for split, spks in split_speakers.items():
        for spk in spks:
            for f in speaker_files[spk]:
                speech_splits[split].append({"path": f, "speaker": spk})

    # 2. ESC-50 fold-disjoint splits (folds 1-3 train, fold 4 val, fold 5 test)
    esc_dir = RAW_DIR / "ESC-50-master"
    esc_csv = esc_dir / "meta" / "esc50.csv"
    noise_splits = {"train": [], "val": [], "test": []}
    with open(esc_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fold = int(row["fold"])
            cat = row["category"]
            wav_path = str((esc_dir / "audio" / row["filename"]).resolve())
            if not os.path.exists(wav_path):
                continue
            item = {
                "path": wav_path,
                "category": cat,
                "group": ESC50_GROUP[cat],
                "stationary": cat in STATIONARY_CLASSES,
                "fold": fold,
                "source": "esc50",
            }
            if fold in (1, 2, 3):
                noise_splits["train"].append(item)
            elif fold == 4:
                noise_splits["val"].append(item)
            else:
                noise_splits["test"].append(item)

    # 3. Canonical classes for classification tasks
    class_names = [
        "clean",
        "synthetic_stat",
        "synthetic_tonal",
        "env_broadband",
        "urban_motor",
        "alarm_tonal",
        "transient_impulse",
        "animal",
        "human_nonverbal",
        "babble",
    ]

    manifest = {
        "speech": speech_splits,
        "speech_speakers": split_speakers,
        "noise": noise_splits,
        "classes": class_names,
        "stationary_classes": sorted(STATIONARY_CLASSES),
        "esc50_group": ESC50_GROUP,
    }
    out_path = CACHE_DIR / "manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[saved] {out_path}")
    for sp in ["train", "val", "test"]:
        print(
            f"  {sp:5s}: {len(split_speakers[sp]):2d} speakers, "
            f"{len(speech_splits[sp]):4d} utterances, "
            f"{len(noise_splits[sp]):4d} ESC-50 noises"
        )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        ok = download_file(url, RAW_DIR / fname)
        if not ok:
            raise RuntimeError(f"Failed downloading {fname}")
    extract_archives()
    build_manifest()

    # Try downloading NSNet2 ONNX models (16kHz & 48kHz)
    for fname, url in NSNET2_URLS:
        download_file(url, MODELS_DIR / fname)


if __name__ == "__main__":
    main()
