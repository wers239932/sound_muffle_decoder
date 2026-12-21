"""Extract DEMAND 16 kHz parquet shards (philgzl/demand) into scene-grouped mono WAVs."""

from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "DEMAND_16k"

SHARDS = [
    "data/16k-000-000000.parquet",
    "data/16k-001-000000.parquet",
    "data/16k-002-000000.parquet",
    "data/16k-002-000001.parquet",
    "data/16k-003-000000.parquet",
    "data/16k-003-000001.parquet",
]


def _decode_ogg_bytes(data: bytes, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        return wav.astype(np.float32), sr
    except Exception:
        chunks = []
        with av.open(io.BytesIO(data), mode="r") as c:
            res = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
            for fr in c.decode(audio=0):
                for rf in res.resample(fr):
                    chunks.append(rf.to_ndarray().reshape(-1))
            for rf in res.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
        return np.concatenate(chunks).astype(np.float32), target_sr


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(OUT_DIR.rglob("*.wav"))
    if len(existing) >= 100:
        print(f"[skip] DEMAND_16k already extracted ({len(existing)} wavs)", flush=True)
        return

    count = 0
    scenes = {}
    for shard in SHARDS:
        lp = hf_hub_download(repo_id="philgzl/demand", filename=shard, repo_type="dataset")
        tbl = pq.read_table(lp)
        names = tbl["name"]
        audios = tbl["audio"]
        for i in range(tbl.num_rows):
            nm = str(names[i].as_py())  # e.g. DKITCHEN_16k/ch01_00.ogg
            parts = nm.replace("\\", "/").split("/")
            scene = parts[0].replace("_16k", "")
            fname = parts[-1]
            # Keep ch01 only to avoid multi-mic duplication of the exact same room audio!
            if not fname.startswith("ch01_"):
                continue
            raw_b = audios[i].as_py()
            wav, sr = _decode_ogg_bytes(raw_b, target_sr=16000)
            sdir = OUT_DIR / scene
            sdir.mkdir(parents=True, exist_ok=True)
            out_p = sdir / fname.replace(".ogg", ".wav")
            sf.write(str(out_p), wav, sr)
            scenes[scene] = scenes.get(scene, 0) + 1
            count += 1
    sz = sum(f.stat().st_size for f in OUT_DIR.rglob("*.wav"))
    print(f"[done] extracted {count} ch01 mono wavs across {len(scenes)} scenes ({sz/1e6:.1f} MB)", flush=True)
    for sc in sorted(scenes):
        print(f"  {sc:14s}: {scenes[sc]} clips")


if __name__ == "__main__":
    main()
