"""Phase 17 block B: fixed mixed-background scenes and their evaluation.

Six scene families sum two or three background sources on top of a primary
speaker, then the denoiser is applied ONCE to the full mixture (the system
input is y = specsub_soft(s + bg)). Separate component references and
transient-event coordinates are stored for evaluation only — never used at
inference. Clean scenes carry speech only.

Families (src1 + src2 (+ src3)):
  1 ambient + transient          4 ambient + bg speech
  2 varying  + transient         5 varying  + bg speech
  3 ambient + varying            6 ambient + transient + bg speech

Levels: the primary speech is normalised to 0.1 active RMS; every background
source track is normalised to unit active RMS and weighted (src1 = 1,
src2 = 10^(lvl2/20) with lvl2 in {0, -6} dB, src3 = 10^(-6/20)); the summed
background is scaled uniformly so rms(bg) gives an exact speech-to-background
SNR of +5 or +15 dB. One common anti-clipping scale is applied to all tracks.
The background speaker always differs from the primary speaker and comes from
the same data split. Train/val use separate ESC-50 folds and speech pools
(seeds 1701/1702). The final test set and ESC-50 fold 5 stay closed.

Commands:
  python -m src.p17_scenes --build            # build + verify both splits
  python -m src.p17_scenes --check            # re-verify the stored cache
  python -m src.p17_scenes --eval --subject NAME=SPEC ...
      SPEC: input | base | env:<ckpt.pt> | corr:<ckpt.pt>
  python -m src.p17_scenes --afc              # 4AFC blind test material
  python -m src.p17_scenes --demos --subject NAME=SPEC ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from .audio_utils import active_rms, frame_energy_db, pearson_corr, rms
from .dataset import load_manifest, read_audio_16k
from .denoisers import apply_denoiser
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .metrics_extra import clean_window_stats, decomp_np
from .noise_only import GROUPS
from .p18_event_support import support_rms, support_unit

SR = 16000
LENGTH = 32000
CACHE = ROOT / "runs" / "specsub_soft" / "p17_scenes"
SNRS = (5.0, 15.0)
LVL2S = (0.0, -6.0)
LVL3_DB = -6.0
SPEECH_ACT_RMS = 0.1
CLIP_PEAK = 0.99

FAMILIES = [
    ("ambient_transient", "ambient", "transient", None),
    ("varying_transient", "varying", "transient", None),
    ("ambient_varying", "ambient", "varying", None),
    ("ambient_bgspeech", "ambient", "bgspeech", None),
    ("varying_bgspeech", "varying", "bgspeech", None),
    ("ambient_transient_bgspeech", "ambient", "transient", "bgspeech"),
]

# (family, n_scenes, n_clean) per split
SPLIT_SIZES = {"train": (96, 48), "val": (32, 16)}
SPLIT_SEEDS = {"train": 1701, "val": 1702}


def esc_pool(split: str, group: str) -> list[dict]:
    folds = (1, 2, 3) if split == "train" else (4,)
    cats = GROUPS[group].split()
    return sorted(
        (
            m
            for m in load_manifest()["noise"][split]
            if m["category"] in cats and int(m["fold"]) in folds
        ),
        key=lambda m: str(m["path"]),
    )


def speech_pool(split: str):
    folder = ROOT / "data" / "cache" / "bench_v4_real" / split
    speech = np.load(folder / "speech.npy", mmap_mode="r")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    idx = [
        i
        for i, m in enumerate(meta)
        if m["class"] in ("esc50_events", "demand_ambient", "clean")
        and rms(np.asarray(speech[i])) > 1e-5
    ]
    return speech, meta, idx


class Cycler:
    """Deterministic without-replacement sampler that wraps around the pool."""

    def __init__(self, items, rng):
        self.items = list(items)
        self.rng = rng
        self.order = []
        self.pos = 0

    def take(self):
        if self.pos >= len(self.order):
            perm = self.rng.permutation(len(self.items))
            self.order = list(perm)
            self.pos = 0
        item = self.items[self.order[self.pos]]
        self.pos += 1
        return item


def peak_crop(z: np.ndarray, length: int, rng) -> np.ndarray:
    if len(z) < length:
        raise ValueError(f"short source: {len(z)} < {length}")
    peak = int(np.argmax(np.abs(z)))
    start = int(
        np.clip(peak - rng.integers(length // 4, 3 * length // 4), 0, len(z) - length)
    )
    return z[start : start + length].astype(np.float32)


def unit_active(x: np.ndarray) -> np.ndarray:
    """Normalise to unit scale-invariant active RMS (relative VAD threshold),
    so source level ratios hold exactly at any measurement scale."""
    r = active_rms_rel(x)
    if r < 1e-6 or not np.any(x):
        raise ValueError("silent source track")
    return (x / r).astype(np.float32)


def transient_track(pool: Cycler, rng, used_files: set, *, event_level="legacy"):
    """1-2 short events from distinct files, placed at non-overlapping spots."""
    if event_level not in ("legacy", "support"):
        raise ValueError(event_level)
    n_ev = int(rng.integers(1, 3))
    track = np.zeros(LENGTH, dtype=np.float32)
    events = []
    files = []
    for _ in range(n_ev):
        for _attempt in range(20):
            m = pool.take()
            if str(m["path"]) not in used_files:
                break
        else:
            raise ValueError("transient pool exhausted within a scene")
        used_files.add(str(m["path"]))
        files.append(Path(m["path"]).name)
        z = read_audio_16k(str(m["path"]))
        L = int(rng.integers(800, 6401))
        ev = peak_crop(z, L, rng)
        if rms(ev, eps=0.0) <= 1e-6:
            raise ValueError(f"empty event: {m['path']}")
        for _attempt in range(50):
            a = int(rng.integers(0, LENGTH - L + 1))
            if all(
                a + L <= b or a >= e for b, e in [(x[0], x[1] + 100) for x in events]
            ):
                break
        else:
            continue
        track[a : a + L] += ev
        events.append([a, a + L])
    if not events:
        raise ValueError("no events placed")
    return (support_unit(track, events) if event_level == "support" else unit_active(track)), events, files


def build_split(split: str, denoiser: str, *, event_level="legacy"):
    if event_level not in ("legacy", "support"):
        raise ValueError(event_level)
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    n_scene, n_clean = SPLIT_SIZES[split]
    speech, sp_meta, sp_idx = speech_pool(split)
    pools = {
        g: Cycler(esc_pool(split, g), rng) for g in ("ambient", "varying", "transient")
    }
    spk_cycle = Cycler(sp_idx, rng)

    rows, arrays = (
        [],
        {k: [] for k in ("input", "speech", "noise", "src1", "src2", "src3")},
    )

    def make_scene(fam, src1_g, src2_g, src3_g, snr, lvl2, signature_seen):
        for _attempt in range(100):
            # primary speaker
            i = int(spk_cycle.take())
            s_raw = np.asarray(speech[i], dtype=np.float32)
            s_act = active_rms(s_raw)
            if s_act < 1e-4:
                continue
            s = s_raw * (SPEECH_ACT_RMS / s_act)
            primary_spk = sp_meta[i]["speaker"]
            used_files = set()

            # src1: continuous ESC-50 group
            m1 = pools[src1_g].take()
            used_files.add(str(m1["path"]))
            t1 = unit_active(peak_crop(read_audio_16k(str(m1["path"])), LENGTH, rng))

            # src2
            ev2, bg2_idx, bg2_spk = [], -1, ""
            if src2_g == "transient":
                t2, ev2, f2 = transient_track(pools["transient"], rng, used_files, event_level=event_level)
                used_files.update(f2)
            elif src2_g == "varying":
                m2 = pools["varying"].take()
                used_files.add(str(m2["path"]))
                t2 = unit_active(
                    peak_crop(read_audio_16k(str(m2["path"])), LENGTH, rng)
                )
                f2 = [Path(m2["path"]).name]
            else:  # bgspeech
                for _t in range(50):
                    j = int(spk_cycle.take())
                    if sp_meta[j]["speaker"] != primary_spk:
                        break
                else:
                    raise ValueError("no second speaker")
                bg2_idx, bg2_spk = j, sp_meta[j]["speaker"]
                t2 = unit_active(np.asarray(speech[j], dtype=np.float32))
                f2 = [f"speech_{j}"]

            # src3 (family 6): background speech
            bg3_idx, bg3_spk = -1, ""
            f3 = [""]
            t3 = np.zeros(LENGTH, dtype=np.float32)
            if src3_g == "bgspeech":
                for _t in range(50):
                    k = int(spk_cycle.take())
                    if sp_meta[k]["speaker"] != primary_spk and k != bg2_idx:
                        break
                else:
                    raise ValueError("no third speaker")
                bg3_idx, bg3_spk = k, sp_meta[k]["speaker"]
                t3 = unit_active(np.asarray(speech[k], dtype=np.float32))
                f3 = [f"speech_{k}"]

            sig = (Path(m1["path"]).name, tuple(f2), tuple(f3), bg2_idx, bg3_idx)
            if sig in signature_seen:
                continue
            signature_seen.add(sig)

            w = [1.0, 10.0 ** (lvl2 / 20.0), 10.0 ** (LVL3_DB / 20.0)]
            bg = w[0] * t1 + w[1] * t2 + w[2] * t3
            g = (SPEECH_ACT_RMS / 10.0 ** (snr / 20.0)) / rms(bg)
            srcs = [(w[j] * g) * t for j, t in enumerate((t1, t2, t3))]
            bg = sum(srcs)
            peak = float(np.max(np.abs(s + bg)))
            f = 1.0
            if peak > CLIP_PEAK:
                f = CLIP_PEAK / peak
                s = s * f
                srcs = [t * f for t in srcs]
                bg = sum(srcs)
            y = apply_denoiser(denoiser, (s + bg).astype(np.float32))
            if y.shape != s.shape or not np.isfinite([s, bg, y]).all():
                raise ValueError("non-finite scene")

            arrays["input"].append(y.astype(np.float32))
            arrays["speech"].append(s.astype(np.float32))
            arrays["noise"].append(bg.astype(np.float32))
            arrays["src1"].append(srcs[0].astype(np.float32))
            arrays["src2"].append(srcs[1].astype(np.float32))
            arrays["src3"].append(srcs[2].astype(np.float32))
            rows.append(
                dict(
                    family=fam,
                    group=fam,
                    **{"class": "p17_scene"},
                    snr_db=float(snr),
                    lvl2_db=float(lvl2),
                    src1_group=src1_g,
                    src2_group=src2_g,
                    src3_group=src3_g or "",
                    src1_file=Path(m1["path"]).name,
                    src2_files=";".join(f2),
                    src3_files=";".join(f3),
                    fg_index=i,
                    bg_fg_index=bg2_idx,
                    bg_fg_index3=bg3_idx,
                    speaker=primary_spk,
                    bg_speaker=bg2_spk,
                    bg_speaker3=bg3_spk,
                    events=json.dumps(ev2),
                    clip_scale=f,
                )
            )
            return
        raise ValueError(f"could not build a unique scene for {fam}")

    for fam, g1, g2, g3 in FAMILIES:
        signature_seen = set()
        for k in range(n_scene):
            snr = SNRS[(k // (n_scene // 4)) % 2]
            lvl2 = LVL2S[k % 2]
            make_scene(fam, g1, g2, g3, snr, lvl2, signature_seen)

    # clean scenes: speech only
    for _ in range(n_clean):
        i = int(spk_cycle.take())
        s_raw = np.asarray(speech[i], dtype=np.float32)
        s_act = active_rms(s_raw)
        if s_act < 1e-4:
            raise ValueError("silent clean speech")
        s = s_raw * (SPEECH_ACT_RMS / s_act)
        f = 1.0
        peak = float(np.max(np.abs(s)))
        if peak > CLIP_PEAK:
            f = CLIP_PEAK / peak
            s = s * f
        y = apply_denoiser(denoiser, s.astype(np.float32))
        z = np.zeros(LENGTH, dtype=np.float32)
        for key in ("input", "speech"):
            arrays[key].append((y if key == "input" else s).astype(np.float32))
        for key in ("noise", "src1", "src2", "src3"):
            arrays[key].append(z)
        rows.append(
            dict(
                family="clean",
                group="clean",
                **{"class": "clean"},
                snr_db=100.0,
                lvl2_db=0.0,
                src1_group="",
                src2_group="",
                src3_group="",
                src1_file="",
                src2_files="",
                src3_files="",
                fg_index=i,
                bg_fg_index=-1,
                bg_fg_index3=-1,
                speaker=sp_meta[i]["speaker"],
                bg_speaker="",
                bg_speaker3="",
                events="[]",
                clip_scale=f,
            )
        )

    data = {k: np.stack(v) for k, v in arrays.items()}
    print(split, len(rows), "scenes", flush=True)
    return data, rows


def active_rms_rel(x: np.ndarray) -> float:
    """Exactly scale-invariant active RMS: float64 frame energies with NO
    epsilon, purely relative threshold (audio_utils.frame_vad has an internal
    +1e-12 energy floor that breaks scale invariance for quiet tracks)."""
    x64 = np.asarray(x, dtype=np.float64)
    frame_len, hop = 400, 128
    pad = frame_len // 2
    x_pad = np.pad(x64, (pad, pad), mode="reflect")
    n_frames = 1 + (len(x_pad) - frame_len) // hop
    strides = (x_pad.strides[0] * hop, x_pad.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x_pad, shape=(n_frames, frame_len), strides=strides
    )
    energy = np.sqrt(np.mean(frames**2, axis=-1))
    peak = float(np.percentile(energy, 95))
    if peak <= 0.0:
        return rms(x)
    act = energy >= peak * 10.0 ** (-28.0 / 20.0)
    sel = x64[np.repeat(act, hop)[: len(x64)]]
    return float(np.sqrt(np.mean(sel**2))) if len(sel) else rms(x)


def verify_split(split: str, data: dict, rows: list[dict], *, event_level="legacy") -> dict:
    """Check actual levels, non-empty events, duplicates, split disjointness."""
    if event_level not in ("legacy", "support"):
        raise ValueError(event_level)
    rep = dict(split=split, n=len(rows), event_level=event_level)
    snr_dev, lvl2_dev, bad_events, min_ev_rms = [], [], 0, 1e9
    for r, i in zip(rows, range(len(rows))):
        if r["group"] == "clean":
            continue
        s, bg = data["speech"][i], data["noise"][i]
        snr_meas = 20.0 * np.log10(active_rms(s) / max(rms(bg), 1e-12))
        snr_dev.append(abs(snr_meas - r["snr_db"]))
        a1, a2 = active_rms_rel(data["src1"][i]), active_rms_rel(data["src2"][i])
        if event_level == "support" and r["src2_group"] == "transient":
            a2 = support_rms(data["src2"][i], json.loads(r["events"]))
            if not a2 > 0:
                raise ValueError("silent labelled event")
        if a1 > 1e-9 and a2 > 1e-9:
            lvl2_dev.append(abs(20.0 * np.log10(a2 / a1) - r["lvl2_db"]))
        if r["src2_group"] == "transient" or r["src3_group"] == "transient":
            tr = data["src2"][i] if r["src2_group"] == "transient" else data["src3"][i]
            for a, b in json.loads(r["events"]):
                e = rms(tr[a:b])
                min_ev_rms = min(min_ev_rms, e)
                if e < 1e-4:
                    bad_events += 1
        # component sum identity
        assert (
            np.max(np.abs(data["src1"][i] + data["src2"][i] + data["src3"][i] - bg))
            < 1e-5
        )
    rep["max_snr_dev_db"] = float(max(snr_dev)) if snr_dev else 0.0
    rep["max_lvl2_dev_db"] = float(max(lvl2_dev)) if lvl2_dev else 0.0
    rep["bad_events"] = bad_events
    rep["min_event_rms"] = float(min_ev_rms) if min_ev_rms < 1e9 else None
    sigs = [
        (r["src1_file"], r["src2_files"], r["src3_files"])
        for r in rows
        if r["group"] != "clean"
    ]
    fam_sigs = {}
    for r, s in zip(rows, sigs):
        fam_sigs.setdefault(r["family"], set()).add(s)
    rep["duplicate_scene_signatures"] = int(
        len(sigs) - sum(len(v) for v in fam_sigs.values())
    )
    # split disjointness of speakers
    other = "val" if split == "train" else "train"
    _, om, _ = speech_pool(other)
    ov = {r["speaker"] for r in rows} & {m["speaker"] for m in om}
    rep["speaker_overlap_other_split"] = len(ov)
    return rep


def build_all(denoiser: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    model, arch, _ = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{denoiser}.pt")
    reports = {}
    for split in ("train", "val"):
        data, rows = build_split(split, denoiser)
        rep = verify_split(split, data, rows)
        # frozen exp11c output on the scenes (cached once, never modified)
        base = predict_array(model, arch, data["input"], batch_size=8)
        assert np.isfinite(base).all()
        np.savez(
            CACHE / f"{split}.npz",
            input=data["input"],
            speech=data["speech"],
            noise=data["noise"],
            src1=data["src1"],
            src2=data["src2"],
            src3=data["src3"],
            base=base,
        )
        (CACHE / f"{split}_meta.json").write_text(json.dumps(rows, indent=1))
        reports[split] = rep
        print(split, "verify:", json.dumps(rep), flush=True)
    (CACHE / "build_report.json").write_text(json.dumps(reports, indent=2))


def load_split(split: str, *, include_base=True):
    keys = ("input", "speech", "noise", "src1", "src2", "src3")
    if include_base:
        keys += ("base",)
    rows = json.loads((CACHE / f"{split}_meta.json").read_text())
    with np.load(CACHE / f"{split}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in keys}, rows


# ---------------------------------------------------------------- evaluation


def load_subject(spec: str, va: dict):
    """Return (name, predictions) for a subject spec on the given split cache."""
    if spec == "input":
        return "input", va["input"].copy()
    if spec == "base":
        return "exp11c", va["base"].copy()
    kind, path = spec.split(":", 1)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "env":
        model, arch, _ = load_phase9_ckpt(
            CKPT_DIR / "exp11c_real_nonvoice_specsub_soft.pt"
        )
        model.load_state_dict(ck["state_dict"])
        name = Path(path).parent.name + "@" + str(ck.get("epoch", "?"))
        return name, predict_array(model, arch, va["input"], batch_size=8)
    if kind == "corr":
        from .p15_corrector import build_corrector, compose_output

        cfg = ck["config"]
        branch = ck["branch"]
        model = build_corrector(branch, cfg["stft_win"], cfg["stft_hop"])
        model.load_state_dict(ck["corrector"])
        model.eval()
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(va["input"]), 8):
                xb = torch.from_numpy(va["input"][s0 : s0 + 8])
                bb = torch.from_numpy(va["base"][s0 : s0 + 8])
                out, _ = compose_output(model, branch, xb, bb)
                outs.append(out.numpy().astype(np.float32))
        name = Path(path).parent.name + "@" + str(ck.get("epoch", "?"))
        return name, np.concatenate(outs)
    if kind == "gate":
        from .p17_gate import Experts, GateNet, gate_forward

        ex = Experts()
        env = ex.env_out(va["input"])
        c3 = ex.c3_out(va["input"], va["base"])
        gate = GateNet(freq_avg=ck.get("variant") == "c2")
        gate.load_state_dict(ck["gate"])
        gate.eval()
        name = Path(path).parent.name + "@" + str(ck.get("epoch", "?"))
        return name, gate_forward(gate, va["input"], va["base"], env, c3)
    raise ValueError(spec)


def component_projection(
    pred: np.ndarray, sources: list[np.ndarray], *, diagnostics: dict | None = None
):
    """Joint least-squares projection of pred onto all sources.
    Returns (energy fractions, coefficients, condition number)."""
    A = np.stack([u - u.mean() for u in sources], axis=1)
    y = pred - pred.mean()
    c, _, rank, sigma = np.linalg.lstsq(A, y, rcond=None)
    cond = float(sigma[0] / sigma[-1]) if rank == len(sources) else float("inf")
    proj = A @ c
    e_tot = float(np.dot(y, y)) + 1e-12
    fracs = [
        float(np.dot(c[j] * A[:, j], c[j] * A[:, j]) / e_tot)
        for j in range(len(sources))
    ]
    garb = float(np.dot(y - proj, y - proj) / e_tot)
    if diagnostics is not None:
        # Each off-diagonal product occurs twice in ||sum_i c_i x_i||².
        parts = A.astype(np.float64) * c
        cross = 200.0 * float(np.triu(parts.T @ parts, k=1).sum()) / e_tot
        diagnostics["proj_cross_pct"] = cross
        diagnostics["proj_balance_pct"] = (
            100.0 * (sum(fracs) + garb) + cross if e_tot > 1e-12 else np.nan
        )
    return fracs, [float(v) for v in c], cond, garb


def event_stats(pred: np.ndarray, tr_ref: np.ndarray, events: list[list[int]]):
    """Event vs neighbouring event-free windows, output and reference."""
    out = []
    for a, b in events:
        L = b - a
        nb = []
        for lo, hi in ((a - L, a), (b, b + L)):
            lo, hi = max(0, lo), min(LENGTH, hi)
            if hi <= lo:
                continue
            if any(not (hi <= x or lo >= y) for x, y in events):
                continue
            nb.append((lo, hi))
        e_out = rms(pred[a:b])
        e_ref = rms(tr_ref[a:b])
        n_out = np.mean([rms(pred[lo:hi]) for lo, hi in nb]) if nb else np.nan
        n_ref = np.mean([rms(tr_ref[lo:hi]) for lo, hi in nb]) if nb else np.nan
        out.append(
            dict(
                ev_rms_out_db=20.0 * np.log10(e_out + 1e-12),
                ev_rms_ref_db=20.0 * np.log10(e_ref + 1e-12),
                contrast_out_db=(
                    20.0 * np.log10(e_out / (n_out + 1e-12)) if nb else np.nan
                ),
                contrast_ref_db=(
                    20.0 * np.log10(e_ref / (n_ref + 1e-12)) if nb else np.nan
                ),
            )
        )
    return out


def evaluate_subject(
    name: str, pred: np.ndarray, va: dict, rows: list[dict]
) -> pd.DataFrame:
    out_rows = []
    for i, r in enumerate(rows):
        row = dict(
            subject=name, family=r["family"], snr_db=r["snr_db"], lvl2_db=r["lvl2_db"]
        )
        p = pred[i]
        if r["group"] == "clean":
            row.update(
                kind="clean",
                clean_rms_db=20.0 * np.log10(rms(p) + 1e-12),
                **clean_window_stats(p),
            )
            out_rows.append(row)
            continue
        s, bg = va["speech"][i], va["noise"][i]
        legacy = {}
        en, es, eg, sdr = decomp_np(p, s, bg, diagnostics=legacy)
        # The two-source fit uses the entire background as one vector.
        # Keep its coefficients and cross term separate from the joint fit.
        row.update({f"sum_{key}": value for key, value in legacy.items()})
        row.update(
            kind="scene",
            N_pct=en,
            S_pct=es,
            Garb_pct=eg,
            SDR=sdr,
            r_n=pearson_corr(p, bg),
            r_s=abs(pearson_corr(p, s)),
            env_r=pearson_corr(frame_energy_db(p), frame_energy_db(bg)),
            rms_vs_n_db=20.0 * np.log10(rms(p) / (rms(bg) + 1e-12)),
        )
        # joint projection onto all components
        srcs, labels = [s, va["src1"][i], va["src2"][i]], ["s", "src1", "src2"]
        if r["src3_group"]:
            srcs.append(va["src3"][i])
            labels.append("src3")
        fracs, coeffs, cond, garb = component_projection(p, srcs, diagnostics=row)
        for lab, fr, co in zip(labels, fracs, coeffs):
            row[f"frac_{lab}"] = 100.0 * fr
            row[f"coef_{lab}"] = co
        row["proj_garb_pct"] = 100.0 * garb
        row["proj_cond"] = cond
        row["ill_conditioned"] = bool(cond > 1e6)
        # events
        if r["src2_group"] == "transient":
            evs = event_stats(p, va["src2"][i], json.loads(r["events"]))
            row["src2_role"] = "transient"
        else:
            evs = []
        if r["src3_group"] == "transient":
            evs += event_stats(p, va["src3"][i], json.loads(r["events"]))
        if evs:
            row["ev_rms_out_db"] = float(np.mean([e["ev_rms_out_db"] for e in evs]))
            row["ev_rms_ref_db"] = float(np.mean([e["ev_rms_ref_db"] for e in evs]))
            cs = [
                e["contrast_out_db"] for e in evs if np.isfinite(e["contrast_out_db"])
            ]
            cr = [
                e["contrast_ref_db"] for e in evs if np.isfinite(e["contrast_ref_db"])
            ]
            row["ev_contrast_out_db"] = float(np.mean(cs)) if cs else np.nan
            row["ev_contrast_ref_db"] = float(np.mean(cr)) if cr else np.nan
        # background voice
        if r["src2_group"] == "bgspeech":
            row["r_bgspeech"] = pearson_corr(p, va["src2"][i])
            row["src2_role"] = "bgspeech"
        if r["src3_group"] == "bgspeech":
            row["r_bgspeech"] = pearson_corr(p, va["src3"][i])
            row["src3_role"] = "bgspeech"
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def cmd_eval(subjects: list[str], split: str = "val"):
    va, rows = load_split(split)
    folder = CACHE / f"eval_{split}"
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    for spec in subjects:
        name, pred = load_subject(spec, va)
        assert np.isfinite(pred).all()
        df = evaluate_subject(name, pred, va, rows)
        df.to_csv(folder / f"{name.replace('/', '_')}.csv", index=False)
        frames.append(df)
        sc = df[df["kind"] == "scene"]
        summ = (
            sc.groupby("family")[
                [
                    "N_pct",
                    "SDR",
                    "S_pct",
                    "Garb_pct",
                    "proj_garb_pct",
                    "proj_cross_pct",
                    "proj_balance_pct",
                    "ill_conditioned",
                    "env_r",
                    "r_s",
                    "frac_src2",
                    "ev_contrast_out_db",
                    "r_bgspeech",
                ]
            ]
            .mean(numeric_only=True)
            .round(2)
        )
        cl = df[df["kind"] == "clean"]["clean_rms_db"]
        print(f"\n=== {name} === clean median RMS {np.median(cl):+.2f} dB")
        print(summ.to_string())
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(folder / "all_subjects.csv", index=False)
    # pivot summary: subject x family core metrics
    sc = all_df[all_df["kind"] == "scene"]
    piv = sc.pivot_table(index="subject", columns="family", values=["N_pct", "SDR"])
    piv.to_csv(folder / "summary_pivot.csv")
    print(f"\nsaved {folder}")


def cmd_demos(subjects: list[str], split: str = "val"):
    """WAV demos: one scene per family per condition quadrant, common scale."""
    import soundfile as sf

    va, rows = load_split(split)
    folder = CACHE / "audio_demos"
    picks = {}
    for i, r in enumerate(rows):
        if r["group"] == "clean":
            continue
        key = (r["family"], r["snr_db"], r["lvl2_db"])
        picks.setdefault(key, i)
    chosen = sorted(set(picks.values()))[:24]
    subs = [("input", va["input"])]
    for spec in subjects:
        subs.append(load_subject(spec, va))
    for i in chosen:
        r = rows[i]
        d = folder / f"{r['family']}_{r['snr_db']:+.0f}_{r['lvl2_db']:+.0f}_{i}"
        d.mkdir(parents=True, exist_ok=True)
        tracks = dict(
            speech=va["speech"][i],
            bg_sum=va["noise"][i],
            src1=va["src1"][i],
            src2=va["src2"][i],
            input=va["input"][i],
        )
        if r["src3_group"]:
            tracks["src3"] = va["src3"][i]
        for name, pred in subs:
            tracks[name] = pred[i]
        peak = max(float(np.max(np.abs(v))) for v in tracks.values())
        scale = 0.85 / max(peak, 1e-9)
        for name, v in tracks.items():
            sf.write(
                d / f"{name}.wav", np.clip(v * scale, -0.99, 0.99), SR, subtype="FLOAT"
            )
    print(f"saved {folder} ({len(chosen)} scenes)")


def cmd_afc():
    """4AFC blind test material on 24 fixed single-source val examples."""
    from .noise_only import build as build_normal

    rng = np.random.default_rng(1703)
    va = build_normal("val", "specsub_soft")
    meta = va["meta"]
    noise_idx = [i for i, m in enumerate(meta) if m["group"] != "clean"]
    # 24 examples: 12 cross-category, 12 same-category tasks
    picked = []
    by_cat = {}
    for i in noise_idx:
        by_cat.setdefault(meta[i]["category"], []).append(i)
    cats = sorted(by_cat)
    for t in range(12):
        cat = cats[t % len(cats)]
        i = by_cat[cat][int(rng.integers(0, len(by_cat[cat])))]
        picked.append((i, "cross"))
    for t in range(12):
        cat = cats[t % len(cats)]
        cand = [j for j in by_cat[cat] if j not in [p[0] for p in picked]]
        if len(cand) < 4:
            cand = by_cat[cat]
        i = cand[int(rng.integers(0, len(cand)))]
        picked.append((i, "same"))
    folder = CACHE / "afc4"
    key = {}
    for q, (i, task_type) in enumerate(picked):
        m = meta[i]
        # distractors
        if task_type == "cross":
            pool = [j for j in noise_idx if meta[j]["category"] != m["category"]]
        else:
            pool = [
                j for j in noise_idx if meta[j]["category"] == m["category"] and j != i
            ]
        pool = [j for j in pool if j != i]
        dist = list(rng.choice(pool, size=3, replace=False))
        refs = [i] + dist
        rng.shuffle(refs)
        pos = {chr(65 + k): int(j) for k, j in enumerate(refs)}
        key[f"task_{q:02d}"] = dict(
            task_type=task_type,
            category=m["category"],
            source_file=m["source_file"],
            group=m["group"],
            val_index=i,
            answer=chr(65 + refs.index(i)),
            variants={
                v: dict(
                    category=meta[j]["category"], source_file=meta[j]["source_file"]
                )
                for v, j in pos.items()
            },
        )
        d = folder / f"task_{q:02d}"
        d.mkdir(parents=True, exist_ok=True)
        # loudness-equalised reference variants (RMS-matched to the true ref)
        true_r = rms(va["noise"][i])
        for v, j in pos.items():
            r = va["noise"][j]
            rr = rms(r)
            r_eq = r * (true_r / rr) if rr > 1e-8 else r
            sf.write(d / f"variant_{v}.wav", r_eq, SR, subtype="FLOAT")
    (CACHE / "afc4_key.json").write_text(json.dumps(key, indent=2))
    print(f"saved {folder} (24 tasks); key stored separately in afc4_key.json")


def cmd_afc_queries(subjects: list[str]):
    """Anonymous 4AFC query WAVs (one per system per task), RMS-matched to the
    true reference; the system-to-query mapping is stored in a separate key."""
    from .noise_only import build as build_normal

    va = build_normal("val", "specsub_soft")
    zb = np.load(ROOT / "runs/specsub_soft/p15_cache/val_specsub_soft_1302.npz")["base"]
    vaq = {
        "input": va["input"],
        "speech": va["speech"],
        "noise": va["noise"],
        "base": zb,
    }
    key = json.loads((CACHE / "afc4_key.json").read_text())
    rng = np.random.default_rng(1703)
    qkey = {}
    preds = []
    for spec in subjects:
        if spec == "input":
            preds.append(("y", vaq["input"]))
        elif spec == "base":
            preds.append(("exp11c", zb))
        else:
            name, pred = load_subject(spec, vaq)
            preds.append((name, pred))
    labels = [p[0] for p in preds]
    order = list(rng.permutation(len(preds)))
    for q, (task, info) in enumerate(sorted(key.items())):
        i = info["val_index"]
        d = CACHE / "afc4" / task
        true_r = rms(va["noise"][i])
        for k, idx in enumerate(order):
            label, pred = preds[idx]
            p = pred[i]
            pr = rms(p)
            p_eq = p * (true_r / pr) if pr > 1e-8 else p
            sf.write(d / f"query_{k + 1}.wav", p_eq, SR, subtype="FLOAT")
            qkey.setdefault(task, {})[f"query_{k + 1}"] = label
    (CACHE / "afc4_query_key.json").write_text(json.dumps(qkey, indent=2))
    print(
        f"saved queries for systems {labels} (anonymous order per task); key in afc4_query_key.json"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--demos", action="store_true")
    p.add_argument("--afc", action="store_true")
    p.add_argument("--afc-queries", action="store_true")
    p.add_argument(
        "--subject",
        action="append",
        default=[],
        help="input | base | env:<ckpt> | corr:<ckpt> (repeatable)",
    )
    a = p.parse_args()
    if a.build:
        build_all("specsub_soft")
    elif a.check:
        for split in ("train", "val"):
            data, rows = load_split(split)
            print(split, "verify:", json.dumps(verify_split(split, data, rows)))
    elif a.eval:
        subs = a.subject or ["input", "base"]
        cmd_eval(subs)
    elif a.demos:
        subs = a.subject or ["input", "base"]
        cmd_demos(subs)
    elif a.afc:
        cmd_afc()
    elif a.afc_queries:
        cmd_afc_queries(a.subject or ["input", "base"])
    else:
        p.error("need one of --build/--check/--eval/--demos/--afc")


if __name__ == "__main__":
    main()
