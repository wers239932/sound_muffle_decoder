"""Opt-in fixed-panel contract; identities must come from actual inputs, not row positions."""

import hashlib
import numpy as np
import pandas as pd

IDENTITY = (
    "scene_id",
    "kind",
    "category",
    "source_file",
    "fg_index",
    "speaker",
    "snr_db",
    "input_sha256",
    "speech_sha256",
    "target_sha256",
)
DIGEST = IDENTITY[-3:]


def wave_hash(x):
    a = np.asarray(x)
    if a.ndim != 1 or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError("expected one finite floating-point waveform")
    # Canonical little-endian float32 is exactly the encoding consumed by the current decoder.
    b = np.ascontiguousarray(a, dtype="<f4")
    return hashlib.sha256(b.tobytes()).hexdigest()


def identities(scene_ids, meta, inputs, speech, targets):
    """IDs are frozen, versioned scene IDs from data assembly, not new row numbers."""
    n = len(meta)
    if not n or any(len(a) != n for a in (scene_ids, inputs, speech, targets)):
        raise ValueError("unequal or empty panel")
    rows = []
    for uid, m, x, s, t in zip(scene_ids, meta, inputs, speech, targets, strict=True):
        if np.shape(x) != np.shape(s) or np.shape(x) != np.shape(t):
            raise ValueError("waveform shape mismatch")
        rows.append(
            dict(
                scene_id=uid,
                kind=m["group"],
                category=m["category"],
                source_file=m["source_file"],
                fg_index=m["fg_index"],
                speaker=m["speaker"],
                snr_db=m["snr_db"],
                input_sha256=wave_hash(x),
                speech_sha256=wave_hash(s),
                target_sha256=wave_hash(t),
            )
        )
    df = pd.DataFrame(rows)
    _canonical(df)
    return df


def _canonical(df):
    missing = set(IDENTITY) - set(df)
    if missing or len(df) == 0:
        raise ValueError(f"empty panel or missing identity fields {sorted(missing)}")
    out = df.loc[:, IDENTITY].copy()
    out["source_file"] = out.source_file.fillna("").astype(str)
    if (out.kind.ne("clean") & out.source_file.eq("")).any():
        raise ValueError("missing non-clean source_file")
    if out.isna().any().any():
        raise ValueError("missing identity value")
    for c in ("scene_id", "kind", "category", "speaker", "source_file", *DIGEST):
        out[c] = out[c].astype(str)
        if c != "source_file" and out[c].str.strip().eq("").any():
            raise ValueError(f"blank identity: {c}")
    for c in DIGEST:
        if not out[c].str.fullmatch("[0-9a-f]{64}").all():
            raise ValueError(f"invalid {c}")
    if out.scene_id.duplicated().any():
        raise ValueError("duplicate scene_id")
    for c in ("snr_db", "fg_index"):
        out[c] = pd.to_numeric(out[c], errors="raise")
        if not np.isfinite(out[c]).all():
            raise ValueError(f"non-finite {c}")
    if not (out.fg_index % 1 == 0).all():
        raise ValueError("non-integer fg_index")
    out["snr_db"] = out.snr_db.astype(float)
    out["fg_index"] = out.fg_index.astype("int64")
    return out.set_index("scene_id").sort_index()


def validate_panel(manifest, actual):
    a, b = _canonical(manifest), _canonical(actual)
    if "bucket" in actual and (actual.bucket.eq("clean") != actual.kind.eq("clean")).any():
        raise ValueError("clean bucket disagrees with scene kind")
    if not a.index.equals(b.index):
        raise ValueError(
            f"panel rows differ: expected {len(a)}, got {len(b)}; missing {len(a.index.difference(b.index))}, extra {len(b.index.difference(a.index))}"
        )
    if not a.equals(b):
        changed = (a != b).any()
        raise ValueError(f"identity differs: {list(changed.index[changed])}")


def validation_panel(data):
    meta = data["meta"]
    return identities([m["scene_id"] for m in meta], meta, data["input"],
                      data["speech"], data["noise"])


def attach_panel(df, panel, manifest):
    if len(df) != len(panel):
        raise ValueError("validation row count differs from panel")
    for column in ("scene_id", *DIGEST):
        df[column] = panel[column].to_numpy()
    validate_panel(manifest, df)


if __name__ == "__main__":
    import argparse
    from .noise_only import build

    parser = argparse.ArgumentParser(description="Freeze the standard validation panel")
    parser.add_argument("output", help="New CSV file")
    args = parser.parse_args()
    frame = validation_panel(build("val", "specsub_soft"))
    frame.to_csv(args.output, index=False, mode="x")
    print(f"Saved {len(frame)} scenes to {args.output}")
