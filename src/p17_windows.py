"""Phase 17 transfer checks (PLAN.md block E): random uniform windows with a
new seed 1704 and window joints for the phase-17 subjects.

Windows: same logic as src/p15_random_windows.py (val speaker/file/SNR pairs
kept, independent uniform window offsets, empty windows marked before
normalisation and not amplified, false output measured separately), but the
subjects are the phase-17 systems: frozen exp11c, the two specialists
(env42@20, c3w512@10) and the candidate (a continued checkpoint, a trained
gate, or the C0 flux switch).

Joints: denoise one contiguous 4 s mixture (seed 1705), then decode identical
2 s windows at 0, 1 and 2 s for both systems. Compare a hard join against
50% overlap-add and measure the error relative to the same noise target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio_utils import mix_at_active_snr, rms
from .dataset import load_manifest, read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .metrics_extra import (
    clean_gap_from_df,
    clean_window_stats,
    decomp_np,
    evaluate_predictions_df,
    summarize_metrics_df,
)
from .noise_only import build
from .p14_random_windows import mix_keep_noise_level
from .p17_gate import (
    Experts,
    GateNet,
    gate_forward,
    spectral_flux_frames,
    stft,
    istft,
)

EMPTY_DB = -40.0
SR = 16000
WIN = 2 * SR
HOP = WIN // 2
RADIUS = SR // 50  # 20 ms on each side
CONTROLS = (WIN - HOP // 2, WIN + HOP // 2)
KINDS = ("ambient", "transient", "varying")


def flux_threshold(ex: Experts) -> float:
    """C0 calibration: 80th percentile of smoothed flux over normal train."""
    from .p17_gate import expert_cache

    ntr = expert_cache("normal_train", ex)
    return float(np.percentile(spectral_flux_frames(ntr["input"]), 80.0))


def flux_switch_out(x_np, env_np, c3_np, thr: float, batch: int = 8):
    """C0 flux switch deployed on numpy arrays (any length)."""
    outs = []
    with torch.no_grad():
        for s0 in range(0, len(x_np), batch):
            x = torch.from_numpy(x_np[s0 : s0 + batch])
            specs = [
                stft(torch.from_numpy(v[s0 : s0 + batch])) for v in (env_np, c3_np)
            ]
            fl = torch.from_numpy(spectral_flux_frames(x_np[s0 : s0 + batch]))
            dec = (fl > thr).float()
            w = (
                torch.stack([1.0 - dec, dec], dim=1)
                .unsqueeze(2)
                .expand(-1, -1, specs[0].shape[1], -1)
            )
            outs.append(
                istft(w[:, 0] * specs[0] + w[:, 1] * specs[1])
                .numpy()
                .astype(np.float32)
            )
    return np.concatenate(outs)


def load_gate(path: str) -> GateNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    freq_avg = ck["variant"] == "c2" if "variant" in ck else ck.get("freq_avg", False)
    gate = GateNet(freq_avg=freq_avg)
    gate.load_state_dict(ck["gate"])
    gate.eval()
    return gate


class Candidate:
    """Phase-17 candidate system: experts + a combiner (gate ckpt or flux),
    or a plain continued checkpoint (env:path, a continue_nv GRU state)."""

    def __init__(self, spec: str, ex: Experts):
        self.spec = spec
        self.ex = ex
        self.tag = spec
        if spec == "flux":
            self.thr = flux_threshold(ex)
            self.tag = "flux_switch"
        elif spec.startswith("env:"):
            ck = torch.load(spec[4:], map_location="cpu", weights_only=True)
            model, arch, _ = load_phase9_ckpt(
                CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
            )
            model.load_state_dict(ck["state_dict"])
            model.eval()
            self.model, self.arch = model, arch
            self.tag = Path(spec[4:]).parent.name + "@" + str(ck.get("epoch", "?"))
        else:
            kind, path = spec.split(":", 1)
            if kind != "gate":
                raise ValueError(f"candidate spec must be flux/gate:/env:: {spec}")
            self.gate = load_gate(path)
            ck = torch.load(path, map_location="cpu", weights_only=True)
            self.tag = Path(path).parent.name + "@" + str(ck.get("epoch", "?"))

    def on_windows(self, y: np.ndarray) -> np.ndarray:
        """Deploy on consecutive non-overlapping 2 s windows (any length)."""
        outs = []
        for s0 in range(0, y.shape[-1], WIN):
            tail = y[s0 : s0 + WIN]
            yc = tail if len(tail) == WIN else np.pad(tail, (0, WIN - len(tail)))
            outs.append(self.on_clip(yc[None])[0][: len(tail)])
        return np.concatenate(outs)

    def on_clip(self, y: np.ndarray) -> np.ndarray:
        """y: [N, T]; GRU candidates take any length natively, gates take 2 s."""
        if self.spec.startswith("env:"):
            return predict_array(self.model, self.arch, y, batch_size=8)
        base = predict_array(self.ex.base_model, self.ex.arch, y, batch_size=8)
        env = self.ex.env_out(y)
        c3 = self.ex.c3_out(y, base)
        if self.spec == "flux":
            return flux_switch_out(y, env, c3, self.thr)
        return gate_forward(self.gate, y, base, env, c3)


def build_windows(seed: int, d: str):
    """Random uniform windows over the val noise recordings (p15 logic)."""
    va = build("val", d)
    length = va["speech"].shape[1]
    sources = load_manifest()["noise"]["val"]
    rng = np.random.default_rng(seed)
    inputs, speeches, noises, metas, empty_flags = [], [], [], [], []
    for i, m in enumerate(va["meta"]):
        if m.get("group") == "clean":
            inputs.append(va["input"][i])
            speeches.append(va["speech"][i])
            noises.append(va["noise"][i])
            metas.append(dict(m))
            empty_flags.append(False)
            continue
        cand = [
            q
            for q in sources
            if q["category"] == m["category"]
            and Path(q["path"]).name == m["source_file"]
        ]
        if len(cand) != 1:
            raise ValueError((m["source_file"], len(cand)))
        z = read_audio_16k(str(cand[0]["path"]))
        start = int(rng.integers(0, len(z) - length + 1))
        crop = z[start : start + length]
        full_rms = rms(z)
        crop_rms = rms(crop, eps=0.0)
        empty = crop_rms < 1e-9 or crop_rms < full_rms * 10.0 ** (EMPTY_DB / 20.0)
        if empty:
            x, s, n = mix_keep_noise_level(va["speech"][i], crop)
        else:
            x, s, n = mix_at_active_snr(va["speech"][i], crop, float(m["snr_db"]))
        y = apply_denoiser(d, x)
        if y.shape != s.shape or not np.isfinite([s, n, y]).all():
            raise ValueError((i, m["source_file"]))
        inputs.append(y)
        speeches.append(s)
        noises.append(n)
        mm = dict(m)
        mm["empty_window"] = bool(empty)
        mm["crop_rms_db"] = float(20 * np.log10(crop_rms + 1e-12))
        mm["full_rms_db"] = float(20 * np.log10(full_rms + 1e-12))
        metas.append(mm)
        empty_flags.append(empty)
    return (
        np.stack(inputs),
        np.stack(speeches),
        np.stack(noises),
        metas,
        np.array(empty_flags),
    )


def cmd_windows(candidate: str, seed: int, d: str):
    ex = Experts()
    inp, sp, nz, metas, empty_flags = build_windows(seed, d)
    print(
        f"rebuilt val: {len(metas)} clips, {int(empty_flags.sum())} empty windows "
        f"(seed {seed}, uniform start, no peak alignment)"
    )

    # subjects: exp11c + both specialists + the candidate
    base = predict_array(ex.base_model, ex.arch, inp, batch_size=8)
    env = ex.env_out(inp)
    c3 = ex.c3_out(inp, base)
    cand = Candidate(candidate, ex)
    cpred = cand.on_clip(inp) if inp.shape[1] == WIN else cand.on_windows(inp)
    preds = {
        "exp11c": base,
        "env42@20": env,
        "c3w512@10": c3,
        cand.tag: cpred,
    }
    assert all(np.isfinite(p).all() for p in preds.values())

    folder = ROOT / "runs" / d / "p17_random_windows" / f"{cand.tag}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if empty_flags.any():
        empty_rows = []
        for tag, pr in preds.items():
            r = []
            for i in np.flatnonzero(empty_flags):
                r.append(20 * np.log10(rms(pr[i], eps=0.0) + 1e-12))
                empty_rows.append(dict(
                    clip=i, model=tag, source_file=metas[i]["source_file"],
                    rms_db=r[-1], **clean_window_stats(pr[i]),
                ))
            print(
                f"empty windows false output RMS ({tag}): median {np.median(r):+.2f} dB, "
                f"mean {np.mean(r):+.2f} dB, n={len(r)}"
            )
        pd.DataFrame(empty_rows).to_csv(folder / "empty_windows.csv", index=False)

    keep = ~empty_flags
    summaries = {}
    for tag, pr in preds.items():
        df = evaluate_predictions_df(
            pr[keep],
            sp[keep],
            nz[keep],
            [m for m, k in zip(metas, keep) if k],
            d,
            tag,
            compute_stoi=False,
        )
        df["kind"] = [m.get("group", m["class"]) for m, k in zip(metas, keep) if k]
        for key in ("category", "source_file", "fg_index", "speaker", "snr_db"):
            df[key] = [m.get(key) for m, k in zip(metas, keep) if k]
        df["clean_gap_db"] = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{tag.replace('@', '_at_')}.csv", index=False)
        summ = summarize_metrics_df(df, ["kind"], decimals=None)
        print(f"\n{tag} clean gap {clean_gap_from_df(df):.2f} dB")
        print(summ.round(4).to_string())
        summaries[tag] = summ
    # deltas vs exp11c and vs both specialists on the target groups
    print("\n=== candidate deltas (active windows) ===")
    for ref_tag in ("exp11c", "env42@20", "c3w512@10"):
        r = summaries[ref_tag]
        line = []
        for kind in KINDS:
            if kind in summaries[cand.tag].index and kind in r.index:
                dN = summaries[cand.tag].loc[kind, "N%"] - r.loc[kind, "N%"]
                dS = summaries[cand.tag].loc[kind, "SDR"] - r.loc[kind, "SDR"]
                line.append(f"{kind} {dN:+.2f}/{dS:+.3f}")
        print(f"vs {ref_tag}: " + " | ".join(line))
    (folder / "meta.json").write_text(
        json.dumps(dict(seed=seed, candidate=candidate, tag=cand.tag), indent=2)
    )
    print(f"saved {folder}")


def _speech_crop(pool, speaker, rng):
    """Use one real utterance of the paired val speaker, without tiling."""
    paths = [item["path"] for item in pool if item["speaker"] == speaker]
    for path in rng.permutation(paths):
        speech = read_audio_16k(str(path))
        if len(speech) >= 2 * WIN:
            start = int(rng.integers(0, len(speech) - 2 * WIN + 1))
            crop = speech[start : start + 2 * WIN]
            if rms(crop) > 1e-5:
                return crop, Path(path).name, start
    raise ValueError(f"No continuous 4 s val speech for {speaker}")


def _joint_metrics(pred, speech, noise):
    """pred contains independent 2 s predictions starting at 0, 1 and 2 s."""
    if pred.shape != (3, WIN) or not np.isfinite(pred).all():
        raise ValueError("Expected three finite 2 s predictions")
    first, middle, last = pred
    hard = np.concatenate([first, last])
    # Blend only the two shared seconds. Outside, keep full weight at the edges.
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, HOP))
    left = first[HOP:] + fade * (middle[:HOP] - first[HOP:])
    right = middle[HOP:] + fade * (last[:HOP] - middle[HOP:])
    ola = np.concatenate([first[:HOP], left, right, last[HOP:]])
    # Both overlaps compare identical samples predicted in different contexts.
    overlap_rms = rms(pred[:-1, HOP:] - pred[1:, :HOP], eps=0.0)
    for stitch, out in (("hard", hard), ("overlap_add", ola)):
        err = out - noise
        control = np.stack([err[t - RADIUS : t + RADIUS] for t in CONTROLS])
        diagnostics = {}
        en, es, eg, sdr = decomp_np(out, speech, noise, diagnostics=diagnostics)
        yield dict(
            stitch=stitch,
            N=en, S=es, Garb=eg, SDR=sdr,
            error_jump=float(abs(err[WIN] - err[WIN - 1])),
            control_jump=float(np.mean([abs(err[t] - err[t - 1]) for t in CONTROLS])),
            joint_error_rms=rms(err[WIN - RADIUS : WIN + RADIUS], eps=0.0),
            control_error_rms=rms(control, eps=0.0),
            overlap_diff_rms=overlap_rms,
            **diagnostics,
        )


def cmd_joints(candidate: str, seed: int, d: str):
    ex = Experts()
    cand = Candidate(candidate, ex)
    # Keep the fixed val file/speaker/SNR pairing. Its original 2 s signals
    # are never used as inputs or references in this experiment.
    meta = build("val", d)["meta"]
    manifest = load_manifest()
    sources = manifest["noise"]["val"]
    rng = np.random.default_rng(seed)
    rows = []
    for i, m in enumerate(meta):
        if m["group"] == "clean":
            continue
        matches = [
            q for q in sources
            if q["category"] == m["category"]
            and Path(q["path"]).name == m["source_file"]
        ]
        if len(matches) != 1:
            raise ValueError((m["source_file"], len(matches)))
        z = read_audio_16k(str(matches[0]["path"]))
        if len(z) < 2 * WIN:
            raise ValueError(f"Need 4 s of contiguous noise: {m['source_file']}")
        start = int(rng.integers(0, len(z) - 2 * WIN + 1))
        crop = z[start : start + 2 * WIN]
        speech, speech_file, speech_start = _speech_crop(
            manifest["speech"]["val"], m["speaker"], rng
        )
        empty = rms(crop, eps=0.0) < max(1e-9, rms(z) * 10.0 ** (EMPTY_DB / 20.0))
        if empty:
            x, s, n = mix_keep_noise_level(speech, crop)
        else:
            x, s, n = mix_at_active_snr(speech, crop, float(m["snr_db"]))
        y = apply_denoiser(d, x)
        if y.shape != (2 * WIN,) or not np.isfinite([s, n, y]).all():
            raise ValueError((i, m["source_file"]))
        windows = np.stack([y[:WIN], y[HOP : HOP + WIN], y[WIN:]])
        base = predict_array(ex.base_model, ex.arch, windows, batch_size=8)
        for tag, pred in (("exp11c", base), (cand.tag, cand.on_clip(windows))):
            for metrics in _joint_metrics(pred, s, n):
                rows.append(dict(
                    clip=i, group=m["group"], category=m["category"],
                    source_file=m["source_file"], noise_start=start,
                    speaker=m["speaker"], speech_file=speech_file,
                    speech_start=speech_start, snr_db=m["snr_db"],
                    empty_window=empty, model=tag, **metrics,
                ))
    if not rows:
        raise ValueError("No joint scenes")
    df = pd.DataFrame(rows)
    folder = ROOT / "runs" / d / "p17_window_joints_v2" / f"{cand.tag}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "joints.csv", index=False)
    print(f"scenes: {df['clip'].nunique()} (repeated sources are dependent)")
    print("Median by model and stitching method:")
    cols = ["error_jump", "control_jump", "joint_error_rms", "control_error_rms",
            "overlap_diff_rms"]
    print(df.groupby(["model", "stitch"])[cols].median().to_string())
    (folder / "meta.json").write_text(
        json.dumps(dict(
            candidate=candidate, tag=cand.tag, seed=seed, denoiser=d,
            sample_rate=SR, window_samples=WIN, hop_samples=HOP,
            boundary=WIN, radius_samples=RADIUS, control_centers=CONTROLS,
            error="output - scaled target noise", jump="abs(error[t] - error[t-1])",
            overlap="RMS between raw predictions on both shared 1 s intervals",
            overlap_add="complementary raised cosine",
        ), indent=2)
    )
    print(f"saved {folder}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--candidate", required=True, help="flux | gate:path | env:path")
    p.add_argument("--windows", action="store_true")
    p.add_argument("--joints", action="store_true")
    p.add_argument("--seed", type=int, default=1704)
    a = p.parse_args()
    if a.windows:
        cmd_windows(a.candidate, a.seed, a.denoiser)
    if a.joints:
        cmd_joints(a.candidate, a.seed + 1, a.denoiser)


if __name__ == "__main__":
    main()
