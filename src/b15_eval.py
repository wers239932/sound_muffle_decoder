"""Validation only. Known-window event scores are not a continuous detector."""
import numpy as np
import torch
from scipy.signal import correlate, find_peaks

from .exp9_two_stage_bgvoice import forward_model
from .metrics_extra import clean_window_stats, decomp_np


def score(y, target):
    return float(np.dot(y, target) / max(np.linalg.norm(y)*np.linalg.norm(target), 1e-12))


def false_peaks(signal, template):
    x, t = signal.astype(float), template.astype(float)
    sums = np.r_[0., np.cumsum(x*x)]
    norm = np.sqrt(np.maximum(sums[len(t):]-sums[:-len(t)], 0)) * np.linalg.norm(t)
    similarity = correlate(x, t, mode="valid", method="fft") / np.maximum(norm, 1e-12)
    return len(find_peaks(np.r_[-1., similarity, -1.], height=.20, distance=len(t))[0])


@torch.inference_mode()
def evaluate(model, arch, val, quiet, events):
    model.eval()
    device = next(model.parameters()).device

    def predict(x):
        out = np.concatenate([forward_model(model, arch, batch.to(device))["wav_n"].cpu().numpy()
                              for batch in torch.from_numpy(x).split(8)])
        if out.shape != x.shape or not np.isfinite(out).all():
            raise ValueError("invalid predictions")
        return out

    rows = []

    def measure(i, group, y, n):
        row = dict(scene=val["meta"][i]["scene_id"], group=group)
        if group == "clean":
            row.update(rms=float(20*np.log10(np.sqrt(np.mean(y*y))+1e-12)),
                       **clean_window_stats(y))
        else:
            diag = {}
            N, S, G, sdr = decomp_np(y, val["speech"][i], n, diagnostics=diag)
            row.update(N=N, S=S, G=G, sdr=sdr, gain_error=abs(diag["coef_n"] - 1))
        rows.append(row)

    for i, y in enumerate(predict(val["input"])):
        measure(i, val["meta"][i]["group"], y, val["noise"][i])
    for j, y in enumerate(predict(quiet["input"])):
        measure(quiet["index"][j], f"quiet{quiet['level'][j]}", y, quiet["noise"][j])
    plus, minus = predict(events["plus"]), predict(events["minus"])
    for j, target in enumerate(events["target"]):
        start = events["pos"][j]
        window = slice(start, start+len(target))
        a, b = plus[j, window], minus[j, window]
        gain = float(np.dot(a-b, target)/np.dot(target, target))
        rows.append(dict(scene=val["meta"][events["index"][j]]["scene_id"],
                         template=val["meta"][events["template"][j]]["scene_id"],
                         group=f"event{events['level'][j]}", gain=gain, gain_error=abs(gain-1),
                         fp_count=false_peaks(minus[j], target),
                         positive=score(a, target), negative=score(b, target),
                         oracle=score(events["bed"][j]+target, target),
                         oracle_negative=score(events["bed"][j], target)))
    summary = {}
    for group in sorted({r["group"] for r in rows}):
        part = [r for r in rows if r["group"] == group]
        stats = {"count": len(part)}
        for k in part[0].keys() - {"scene", "group", "template"}:
            values = np.asarray([r[k] for r in part], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError((group, k))
            if k == "fp_count":
                stats["fp_per_min"] = float(values.sum()*60*16000/(len(part)*minus.shape[1]))
            elif k in ("positive", "negative", "oracle", "oracle_negative"):
                stats[k+"_hits"] = int((values >= .20).sum())
            else:
                stats[k] = float(values.max() if k == "clean_max_20ms_db" else values.mean())
        summary[group] = stats
    return summary, rows
