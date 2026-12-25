"""Optional, versioned cache for CPU inference: no trust in legacy base/c3 arrays.
Does not replace historical outputs. Hashes are for reproducibility, not authentication.
"""

import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
import numpy as np
import scipy
import torch


def _json(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf8")


def _arr(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(_json([a.dtype.str, a.shape]))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def file_digest(p):
    with open(p, "rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
        return h.hexdigest()


def _model(m):
    s = {k: _arr(v.detach().cpu().numpy()) for k, v in m.state_dict().items()}
    return hashlib.sha256(_json(s)).hexdigest()


def compute_or_load(root, name, arrays, metadata, modules, files, config, compute):
    """Small reference implementation; compute must return a dict of float32 arrays [N,T]."""
    if not name.isidentifier():
        raise ValueError("invalid cache role")
    x = np.asarray(arrays["input"])
    if x.ndim != 2 or x.dtype != np.float32 or len(metadata) != len(x):
        raise ValueError("invalid panel")
    for a in arrays.values():
        if a.shape != x.shape or not np.isfinite(a).all():
            raise ValueError("invalid input array")
    params = dict(
        schema=1,
        name=name,
        arrays={k: _arr(a) for k, a in arrays.items()},
        meta_hash=hashlib.sha256(_json(metadata)).hexdigest(),
        states={k: _model(v) for k, v in modules.items()},
        files={k: file_digest(p) for k, p in files.items()},
        config=config,
        runtime=dict(
            python=platform.python_version(),
            machine=platform.machine(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            scipy=scipy.__version__,
            threads=torch.get_num_threads(),
            backend=torch.__config__.show(),
        ),
    )
    key = hashlib.sha256(_json(params)).hexdigest()
    path = Path(root) / f"{name}_{key}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)

    def check(outputs):
        if set(outputs) != {"base", "env42", "c3"}:
            raise ValueError("missing or unexpected expert output")
        for k, a in outputs.items():
            if a.shape != x.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"invalid cached array {k}")
        return {k: _arr(v) for k, v in outputs.items()}

    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            rec = json.loads(str(z["identity"].item()))
            outputs = {k: z[k] for k in ["base", "env42", "c3"]}
        if rec["params"] != params or rec["outputs"] != check(outputs):
            raise ValueError("cache identity or content changed")
        return outputs, key
    result = compute()
    hashes = check(result)
    identity = json.dumps(dict(params=params, outputs=hashes), sort_keys=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=name, suffix=".tmp", delete=False
        ) as t:
            tmp = Path(t.name)
            np.savez(t, identity=identity, **result)
            t.flush()
            os.fsync(t.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return result, key


def expert_set(name, ex, root):
    from . import p17_gate as g
    from .noise_only import build

    if name not in ("normal_train", "normal_val", "mixed_train", "mixed_val"):
        raise ValueError(name)
    split = name.split("_")[-1]
    if name.startswith("normal_"):
        # No stale fixed p15_cache arrays or predictions may enter a new strict run.
        d = build(split, "specsub_soft", seed=1301 if split == "train" else None)
        meta = d["meta"]
    else:
        # Phase18 B3 explicitly reuses the exact existing mixed waveforms, not their cached exp11c predictions.
        d, meta = g.load_scenes(split, include_base=False)
    x = d["input"]
    arr = {
        k: d[k] for k in ["input", "speech", "noise", "src1", "src2", "src3"] if k in d
    }
    src = Path(__file__).resolve().parent
    files = {p.name: p for p in sorted(src.glob("*.py"))}
    files.update(
        exp11c=g.CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt",
        env42=g.ENV42_CK,
        c3=g.C3_CK,
    )

    def compute():
        base = g.predict_array(ex.base_model, ex.arch, x, batch_size=8)
        return dict(base=base, env42=ex.env_out(x), c3=ex.c3_out(x, base))

    outputs, key = compute_or_load(
        root,
        name,
        arr,
        meta,
        dict(exp11c=ex.base_model, env42=ex.env_model, c3=ex.corr),
        files,
        dict(denoiser="specsub_soft", base_arch=ex.arch, batch=8, split=split),
        compute,
    )
    return dict(
        input=x,
        speech=d["speech"],
        noise=d["noise"],
        meta=meta,
        cache_key=key,
        **outputs,
    )
