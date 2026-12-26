"""Immutable source snapshot and per-mixture trace for future B17 builds."""
import hashlib
import json
import platform
from pathlib import Path
from types import FunctionType

import numpy as np
import scipy
import soundfile

from . import dataset, prepare_bench_v4_real as v4
from .laptop_prepare import digest


def freeze(home, pools, plan, ids, cache):
    files = {Path(m["path"]) for k in ("speech", "esc50", "demand") for m in pools[k]["train"]}
    files.update(Path(p) for group in pools["rirs"]["train"].values() for p in group)
    files.update(cache)
    files.add(dataset.MANIFEST_PATH)
    files.update(Path(__file__).with_name(k+".py") for k in (
        "b17_prepare", "b17_provenance", "prepare_bench_v4_real", "audio_utils",
        "bg_voice_fx", "dataset", "denoisers"))
    recipe = dict(version=2, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, soundfile=soundfile.__version__, ids=ids, plan=plan,
                  pools={k: [m["path"] for m in pools[k]["train"]] for k in ("speech","esc50","demand")},
                  rirs=pools["rirs"]["train"], files={str(p): digest(p) for p in sorted(files)})
    raw = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    lock = home/"recipe.json"
    if lock.exists():
        if lock.read_bytes() != raw:
            raise ValueError("B17 generator, plan or sources changed, cannot resume")
    elif any((home/name).exists() for name in ("partial.npy","partial.jsonl")):
        raise ValueError("cannot resume unversioned partial generation")
    else:
        temp = home/"recipe.tmp"
        temp.write_bytes(raw)
        temp.replace(lock)
    return hashlib.sha256(raw).hexdigest(), recipe["files"]


def traced_mixer(files):
    # Bind readers on private functions. Shared modules remain unchanged.
    trace = []
    def bind(fn, **hooks):
        return FunctionType(fn.__code__, dict(fn.__globals__, **hooks), fn.__name__, fn.__defaults__)
    def reader(fn, kind):
        def read(path, *args, **kwargs):
            p = Path(path)
            if digest(p) != files[str(p)]:
                raise ValueError("source changed during generation")
            x = fn(path, *args, **kwargs)
            trace.append(dict(kind=kind, path=str(p.relative_to(v4.ROOT)), sha256=files[str(p)],
                              samples=len(x), pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
            return x
        return read
    def crop(x, length, rng, loop=True):
        state = np.random.default_rng()
        state.bit_generator.state = rng.bit_generator.state
        size = len(x)
        if size < length and loop:
            size *= int(np.ceil(length/max(size, 1)))
        start = int(state.integers(size-length+1)) if size >= length else 0
        result = dataset.crop_or_loop(x, length, rng, loop)
        trace.append(dict(kind="crop", source_samples=len(x), start=start, length=length,
                          loop=bool(length > len(x) and loop),
                          sha256=hashlib.sha256(result.tobytes()).hexdigest()))
        return result
    speech = bind(dataset.make_speech_clip, read_audio_16k=reader(dataset.read_audio_16k, "foreground"),
                  crop_or_loop=crop)
    mix = bind(v4._make_v4_mixture, make_speech_clip=speech, crop_or_loop=crop,
               read_audio_16k=reader(v4.read_audio_16k, "background"), _load_rir=reader(v4._load_rir, "rir"))
    def render(*args):
        trace.clear()
        result = mix(*args)
        result["meta"]["sources"] = list(trace)
        return result
    return render
