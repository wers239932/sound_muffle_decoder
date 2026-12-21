"""Download & unpack Phase 11 real-world datasets cleanly (deletes archives after verify).

Downloads:
  - LibriSpeech train-clean-100 (6.39 GB tar.gz -> ~6.8 GB unpacked, 251 speakers, ~100 h!)
  - OpenSLR SLR28 RIRs & Noises (1.31 GB zip -> real room RIRs + point-source & isotropic noises)
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

ITEMS = [
    (
        "librispeech_tc100",
        "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        RAW_DIR / "train-clean-100.tar.gz",
        RAW_DIR / "LibriSpeech" / "train-clean-100",
    ),
    (
        "slr28_rirs_noises",
        "https://www.openslr.org/resources/28/rirs_noises.zip",
        RAW_DIR / "rirs_noises.zip",
        RAW_DIR / "RIRS_NOISES",
    ),
]


def download_file(url: str, dst: Path, max_retries: int = 15) -> None:
    import time
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    last_pct = -1
    for attempt in range(1, max_retries + 1):
        done = dst.stat().st_size if dst.exists() else 0
        if total > 0 and done >= total:
            return
        headers = {"User-Agent": "Mozilla/5.0 (Phase11-research)"}
        mode = "wb"
        if done > 0:
            headers["Range"] = f"bytes={done}-"
            mode = "ab"
            print(f"  [resume] {dst.name} from {done/1e9:.2f} GB (attempt {attempt}/{max_retries})", flush=True)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                cr = r.headers.get("Content-Range")
                if cr and "/" in cr:
                    total = int(cr.split("/")[-1])
                elif r.status == 200:
                    total = int(r.headers.get("Content-Length") or 0)
                    if done > 0 and mode == "ab":
                        # Server ignored Range header; restart cleanly
                        done = 0
                        mode = "wb"
                with open(dst, mode) as f:
                    while True:
                        chunk = r.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total > 0:
                            pct = int(done * 100 / total)
                            if pct >= last_pct + 5 or pct == 100:
                                print(f"  [dl] {dst.name}: {pct:3d}% ({done/1e9:.2f}/{total/1e9:.2f} GB)", flush=True)
                                last_pct = pct
            if total == 0 or done >= total:
                return
        except Exception as e:
            print(f"  [warn] {dst.name} attempt {attempt} failed: {e}", flush=True)
            time.sleep(3)
    raise RuntimeError(f"Failed to complete download of {dst.name} after {max_retries} attempts")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # First remove duplicate already-unpacked archives (~1.33 GB freed cleanly!)
    for old_arch in ["dev-clean.tar.gz", "test-clean.tar.gz", "ESC-50-master.zip"]:
        p = RAW_DIR / old_arch
        if p.exists():
            # Verify corresponding unpacked dir exists
            ok = (
                (old_arch == "dev-clean.tar.gz" and (RAW_DIR / "LibriSpeech" / "dev-clean").exists())
                or (old_arch == "test-clean.tar.gz" and (RAW_DIR / "LibriSpeech" / "test-clean").exists())
                or (old_arch == "ESC-50-master.zip" and (RAW_DIR / "ESC-50-master" / "audio").exists())
            )
            if ok:
                sz = p.stat().st_size
                p.unlink()
                print(f"[freed] removed unpacked duplicate {old_arch} ({sz/1e9:.3f} GB)", flush=True)

    for name, url, arc, marker in ITEMS:
        if marker.exists() and any(marker.iterdir()):
            print(f"[skip] {name} already unpacked at {marker}", flush=True)
            continue
        print(f"\n=== Fetching {name} ===", flush=True)
        download_file(url, arc)
        print(f"  [unpack] {arc.name} ...", flush=True)
        if arc.suffix == ".zip":
            with zipfile.ZipFile(arc, "r") as zf:
                zf.extractall(RAW_DIR)
        else:
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(RAW_DIR)
        if marker.exists() and any(marker.iterdir()):
            sz = arc.stat().st_size
            arc.unlink()
            print(f"  [done] {name} unpacked, removed archive ({sz/1e9:.3f} GB)", flush=True)
        else:
            raise RuntimeError(f"Expected unpacked marker missing: {marker}")

    # Report total raw/ size
    total = sum(f.stat().st_size for f in RAW_DIR.rglob("*") if f.is_file())
    print(f"\n[TOTAL data/raw] = {total/1e9:.2f} GB", flush=True)
    for p in sorted(RAW_DIR.iterdir()):
        if p.is_dir():
            sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            print(f"  {p.name:20s}: {sz/1e9:.2f} GB")


if __name__ == "__main__":
    main()
