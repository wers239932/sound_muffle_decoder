"""Known-window detector sanity check. No threshold fitting or model selection."""

import numpy as np

from .p18_event_support import relative_event


def score(output, without_event, bed, event, speech):
    """Separate single-output NCC from signed gains and paired response."""
    sources = np.column_stack((bed, event, speech)).astype(np.float64)
    y = np.asarray(output, dtype=np.float64)
    gains, _, rank, _ = np.linalg.lstsq(sources, y, rcond=None)
    if rank != 3:
        raise ValueError("dependent source signals")
    e = sources[:, 1]
    yc, ec = y - y.mean(), e - e.mean()
    norm = np.linalg.norm(yc) * np.linalg.norm(ec)
    return dict(ncc=float(yc @ ec / norm) if norm else 0.0,
                bed_gain=float(gains[0]), event_gain=float(gains[1]),
                speech_gain=float(gains[2]),
                paired_gain=float((y - without_event) @ e / (e @ e)))


def controls():
    # Orthogonal synthetic sources isolate the effect of the background level.
    rng = np.random.default_rng(1801)
    samples = rng.normal(size=(3200, 3))
    bed, template, speech = np.linalg.qr(samples - samples.mean(axis=0))[0].T
    event = relative_event(template, bed, 0, -20)
    for name, b, e, s in (
        ("truth", 1, 1, 0), ("half_bed", .5, 1, 0),
        ("missing", 1, 0, 0), ("inverted", 1, -1, 0),
        ("quiet", .01, .01, 0), ("speech_leak", 1, 1, .5),
    ):
        baseline = b * bed + s * speech
        yield name, score(baseline + e * event, baseline, bed, event, speech)


if __name__ == "__main__":
    for label, values in controls():
        print(label, *(f"{k}={v:.5f}" for k, v in values.items()))
