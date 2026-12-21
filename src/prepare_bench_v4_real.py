"""Build real-world benchmark `data/cache/bench_v4_real` + 4s gold-transcript ASR subset.

Combines:
  - LibriSpeech `train-clean-100` (train) + exact same held-out val/test speakers from `manifest.json`
    (zero leakage across ALL earlier phases exp1..exp10!).
  - Real & simulated room impulse responses from OpenSLR SLR28 (`RIRS_NOISES`), split by room/file.
  - Real ambient scenes from `DEMAND_16k`, strictly split by environment scene:
      * val  scenes: OHALLWAY, NPARK
      * test scenes: SCAFE, TMETRO, OOFFICE, STRAFFIC
      * train scenes: all remaining scenes
  - ESC-50 non-voice events (exact same fold split: 1-3 train / 4 val / 5 test).
  - Steady-state 1.5s pre-roll on reverberant voices + 50% mild foreground-mic room reverb!
  - Realistic SNR choices: [0, 3, 6, 10, 14] +/- 1.5 dB (plus `clean` control).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from tqdm import tqdm

from .audio_utils import SR, align_length, frame_vad, mix_at_active_snr, resample_exact, rms
from .bg_voice_fx import apply_loudspeaker_voice
from .dataset import crop_or_loop, load_manifest, make_speech_clip, read_audio_16k
from .denoisers import apply_denoiser, deepfilternet_apply

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "cache" / "bench_v4_real"
ASR_DIR = ROOT / "data" / "cache" / "bench_v4_asr4s"

LENGTH = 2 * SR
ASR_LEN = 4 * SR
SNR_CHOICES = [0.0, 3.0, 6.0, 10.0, 14.0]
VAL_SCENES = {"OHALLWAY", "NPARK"}
TEST_SCENES = {"PCAFETER", "TMETRO", "OOFFICE", "STRAFFIC"}

CLASSES_V4 = [
    ("distant_voice", 350, 40, 50),
    ("loudspeaker_voice", 350, 40, 50),
    ("single_bg_speaker", 350, 40, 50),
    ("babble", 250, 40, 50),
    ("demand_ambient", 300, 40, 50),
    ("esc50_events", 200, 40, 50),
    ("clean", 200, 40, 50),
]


def _scan_librispeech_dir(base_dir: Path, prefix: str) -> list[dict[str, str]]:
    items = []
    if not base_dir.exists():
        return items
    # Read transcripts once per chapter
    for trans_p in base_dir.rglob("*.trans.txt"):
        txt_map = {}
        for line in trans_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                txt_map[parts[0]] = parts[1]
        for flac in trans_p.parent.glob("*.flac"):
            utt_id = flac.stem
            spk = flac.parts[-3]
            items.append({
                "path": str(flac),
                "speaker": f"{prefix}_{spk}",
                "text": txt_map.get(utt_id, ""),
            })
    return items


def _build_pools(manifest: dict) -> dict:
    # Keep exact val & test speakers from original manifest so old vs new comparisons are strictly fair!
    val_sp = manifest["speech"]["val"]
    test_sp = manifest["speech"]["test"]
    held_spks = {it["speaker"] for it in val_sp} | {it["speaker"] for it in test_sp}

    tc100 = _scan_librispeech_dir(RAW / "LibriSpeech" / "train-clean-100", "tc100")
    orig_tr = [dict(it) for it in manifest["speech"]["train"] if it["speaker"] not in held_spks]
    # Add text to val/test items using trans.txt lookup
    text_idx: dict[str, str] = {}
    for sub in ["dev-clean", "test-clean"]:
        for it in _scan_librispeech_dir(RAW / "LibriSpeech" / sub, sub):
            text_idx[Path(it["path"]).name] = it["text"]
    for it in val_sp:
        it.setdefault("text", text_idx.get(Path(it["path"]).name, ""))
    for it in test_sp:
        it.setdefault("text", text_idx.get(Path(it["path"]).name, ""))

    train_sp = [it for it in tc100 if it["speaker"] not in held_spks] + orig_tr
    print(f"[speech] train={len(train_sp)} utts, val={len(val_sp)}, test={len(test_sp)}", flush=True)

    # RIR pools (OpenSLR SLR28: real_rirs_isotropic_noises + simulated_rirs)
    rir_root = RAW / "RIRS_NOISES"
    real_rirs = sorted(str(p) for p in (rir_root / "real_rirs_isotropic_noises").glob("*rir*.wav")) if rir_root.exists() else []
    sim_small = sorted(str(p) for p in (rir_root / "simulated_rirs" / "smallroom").rglob("*.wav")) if (rir_root / "simulated_rirs" / "smallroom").exists() else []
    sim_med = sorted(str(p) for p in (rir_root / "simulated_rirs" / "mediumroom").rglob("*.wav")) if (rir_root / "simulated_rirs" / "mediumroom").exists() else []
    sim_large = sorted(str(p) for p in (rir_root / "simulated_rirs" / "largeroom").rglob("*.wav")) if (rir_root / "simulated_rirs" / "largeroom").exists() else []
    rng = np.random.default_rng(777)

    def _split_list(lst: list[str], v_frac: float = 0.1, t_frac: float = 0.1):
        arr = list(lst)
        rng.shuffle(arr)
        n = len(arr)
        nv = max(1, int(n * v_frac)) if n >= 10 else 0
        nt = max(1, int(n * t_frac)) if n >= 10 else 0
        return arr[nv + nt :], arr[:nv], arr[nv : nv + nt]

    # Prefer real RIRs for real-world test/val!
    rr_tr, rr_va, rr_te = _split_list(real_rirs, 0.15, 0.20)
    ss_tr, ss_va, ss_te = _split_list(sim_small[:2000], 0.10, 0.10)
    sm_tr, sm_va, sm_te = _split_list(sim_med[:2000], 0.10, 0.10)
    sl_tr, sl_va, sl_te = _split_list(sim_large[:2000], 0.10, 0.10)

    rirs = {
        "train": {"far": rr_tr + sm_tr + sl_tr, "near": ss_tr + sm_tr[:400]},
        "val": {"far": rr_va + sm_va + sl_va, "near": ss_va + sm_va[:50]},
        "test": {"far": rr_te + sm_te + sl_te, "near": ss_te + sm_te[:50]},
    }
    for sp in ["train", "val", "test"]:
        print(f"[rirs/{sp}] far={len(rirs[sp]['far'])} (real={len([p for p in rirs[sp]['far'] if 'real_rirs' in p])}) near={len(rirs[sp]['near'])}", flush=True)

    # DEMAND scene-disjoint pools
    dem_root = RAW / "DEMAND_16k"
    dem = {"train": [], "val": [], "test": []}
    if dem_root.exists():
        for sc_dir in sorted(p for p in dem_root.iterdir() if p.is_dir()):
            sc = sc_dir.name
            wavs = [{"path": str(w), "scene": sc} for w in sorted(sc_dir.glob("*.wav"))]
            if sc in TEST_SCENES:
                dem["test"].extend(wavs)
            elif sc in VAL_SCENES:
                dem["val"].extend(wavs)
            else:
                dem["train"].extend(wavs)
    for sp in ["train", "val", "test"]:
        scenes = sorted({it["scene"] for it in dem[sp]})
        print(f"[demand/{sp}] {len(dem[sp])} clips, scenes={scenes}", flush=True)

    return {
        "speech": {"train": train_sp, "val": val_sp, "test": test_sp},
        "rirs": rirs,
        "demand": dem,
        "esc50": manifest["noise"],
    }


def _load_rir(path: str, max_sec: float = 1.2) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        # Pick 1 random channel? Take channel 0 deterministically for cleanliness
        x = x[:, 0]
    if sr != SR:
        x = resample_exact(x, sr, SR)
    max_n = int(max_sec * SR)
    if len(x) > max_n:
        x = x[:max_n]
    # Peak align direct arrival to start so there is no huge silent latency shift!
    pk_idx = int(np.argmax(np.abs(x)))
    pre = min(pk_idx, 32)
    x = x[pk_idx - pre :]
    norm = float(np.sqrt(np.sum(x ** 2)))
    if norm > 1e-8:
        x /= norm
    return x.astype(np.float32)


def _convolve_steady(x: np.ndarray, rir: np.ndarray, out_len: int) -> np.ndarray:
    full = signal.fftconvolve(x, rir, mode="full")[: len(x)].astype(np.float32)
    if len(full) >= out_len:
        st = len(full) - out_len
        y = full[st : st + out_len].copy()
    else:
        y = align_length(full, out_len)
    return y


def _make_v4_mixture(pools: dict, split: str, cls: str, snr_db: float, length: int, rng: np.random.Generator) -> dict:
    sp_pool = pools["speech"][split]
    far_rirs = pools["rirs"][split]["far"]
    near_rirs = pools["rirs"][split]["near"]
    dem_pool = pools["demand"][split]
    esc_pool = pools["esc50"][split]

    pre_pad = int(1.2 * SR)
    s_raw, spk = make_speech_clip(sp_pool, length + pre_pad, rng, mode="natural")
    if near_rirs and rng.random() < 0.50:
        rir_fg = _load_rir(near_rirs[int(rng.integers(0, len(near_rirs)))], max_sec=0.5)
        s = _convolve_steady(s_raw, rir_fg, length)
        fg_rev = True
    else:
        s = s_raw[pre_pad : pre_pad + length].copy()
        fg_rev = False

    meta = {"class": cls, "speaker": spk, "fg_reverb": fg_rev, "source": "real"}
    if cls == "clean":
        act = frame_vad(s, frame_len=400, hop_len=128)
        s_act = s[np.repeat(act, 128)[: len(s)]] if act.any() else s
        r = rms(s_act)
        if r > 1e-8:
            s = s * (0.1 / r)
        pk = float(np.max(np.abs(s)))
        if pk > 0.99:
            s *= 0.99 / pk
        meta.update({"snr_db": 100.0, "category": "clean", "speech_coverage": float(np.mean(act))})
        return {"noisy": s.copy(), "speech": s.astype(np.float32), "noise": np.zeros_like(s), "meta": meta}

    if cls == "distant_voice":
        other = [it for it in sp_pool if it["speaker"] != spk]
        it = other[int(rng.integers(0, len(other)))]
        w = crop_or_loop(read_audio_16k(it["path"]), length + pre_pad, rng, loop=True)
        # Gentle air-absorption bandpass + REAL room RIR!
        lp_hz = float(rng.uniform(1800.0, 4200.0))
        hp_hz = float(rng.uniform(90.0, 220.0))
        sos = signal.butter(3, [hp_hz / (SR / 2), min(lp_hz / (SR / 2), 0.92)], btype="band", output="sos")
        wf = signal.sosfilt(sos, w).astype(np.float32)
        if far_rirs:
            rir = _load_rir(far_rirs[int(rng.integers(0, len(far_rirs)))], max_sec=1.2)
            n = _convolve_steady(wf, rir, length)
            meta["source"] = "real_rir" if "real_rirs" in far_rirs[0] else "slr28_rir"
        else:
            n = wf[pre_pad : pre_pad + length].copy()
        meta["category"] = "distant_voice"
    elif cls == "loudspeaker_voice":
        other = [it for it in sp_pool if it["speaker"] != spk]
        it = other[int(rng.integers(0, len(other)))]
        w = crop_or_loop(read_audio_16k(it["path"]), length + pre_pad, rng, loop=True)
        pa = apply_loudspeaker_voice(w, rng, SR, out_len=length + pre_pad)
        # Layer a real SLR28 hall/room RIR lightly on 70% of clips for authentic room acoustics!
        if far_rirs and rng.random() < 0.70:
            rir = _load_rir(far_rirs[int(rng.integers(0, len(far_rirs)))], max_sec=1.0)
            n = _convolve_steady(pa, rir, length)
        else:
            n = pa[pre_pad : pre_pad + length].copy()
        meta["category"] = "loudspeaker_voice"
    elif cls == "single_bg_speaker":
        other = [it for it in sp_pool if it["speaker"] != spk]
        it = other[int(rng.integers(0, len(other)))]
        w = crop_or_loop(read_audio_16k(it["path"]), length + pre_pad, rng, loop=True)
        if near_rirs and rng.random() < 0.40:
            rir = _load_rir(near_rirs[int(rng.integers(0, len(near_rirs)))], max_sec=0.5)
            n = _convolve_steady(w, rir, length)
        else:
            n = w[pre_pad : pre_pad + length].copy()
        meta["category"] = "single_bg_speaker"
    elif cls == "babble":
        other = [it for it in sp_pool if it["speaker"] != spk]
        k = int(rng.integers(2, 5))
        mix = np.zeros(length, dtype=np.float32)
        for _ in range(k):
            it = other[int(rng.integers(0, len(other)))]
            w = crop_or_loop(read_audio_16k(it["path"]), length, rng, loop=True)
            r = rms(w)
            if r > 1e-8:
                w /= r
            mix += w * float(rng.uniform(0.6, 1.4))
        n = mix
        meta["category"] = f"babble_{k}spk"
    elif cls == "demand_ambient" and dem_pool:
        it = dem_pool[int(rng.integers(0, len(dem_pool)))]
        w = read_audio_16k(it["path"])
        n = crop_or_loop(w, length, rng, loop=True)
        meta["category"] = it["scene"]
        meta["source"] = "demand"
    else:
        it = esc_pool[int(rng.integers(0, len(esc_pool)))]
        w = read_audio_16k(it["path"])
        best, best_r = None, -1.0
        for _ in range(5):
            cw = crop_or_loop(w, length, rng, loop=True)
            cr = rms(cw)
            if cr > best_r:
                best, best_r = cw, cr
            if cr > 0.01:
                break
        n = best if best is not None else np.zeros(length, dtype=np.float32)
        meta["category"] = it["category"]
        meta["source"] = "esc50"

    nr = rms(n)
    if nr > 1e-8:
        n = n / nr
    y, s_out, n_out = mix_at_active_snr(s, n.astype(np.float32), snr_db=snr_db, target_active_rms=0.1)
    meta["snr_db"] = float(snr_db)
    meta["speech_coverage"] = float(np.mean(frame_vad(s_out)))
    return {"noisy": y, "speech": s_out, "noise": n_out, "meta": meta}


def build_base_split(pools: dict, split: str, idx_col: int, seed: int) -> None:
    sdir = OUT_DIR / split
    sdir.mkdir(parents=True, exist_ok=True)
    if (sdir / "meta.json").exists() and (sdir / "noisy.npy").exists():
        print(f"[skip base v4] {split}", flush=True)
        return
    rng = np.random.default_rng(seed)
    plan = [(row[0], row[idx_col]) for row in CLASSES_V4]
    total = sum(k for _, k in plan)
    noisy = np.zeros((total, LENGTH), dtype=np.float32)
    speech = np.zeros((total, LENGTH), dtype=np.float32)
    noise = np.zeros((total, LENGTH), dtype=np.float32)
    metas = []
    idx = 0
    for ci, (cls, cnt) in enumerate(plan):
        for k in tqdm(range(cnt), desc=f"v4 {split}/{cls}", leave=False):
            snr_db = 100.0 if cls == "clean" else float(SNR_CHOICES[k % len(SNR_CHOICES)] + rng.uniform(-1.5, 1.5))
            m = _make_v4_mixture(pools, split, cls, snr_db, LENGTH, rng)
            noisy[idx] = m["noisy"]
            speech[idx] = m["speech"]
            noise[idx] = m["noise"]
            mt = dict(m["meta"])
            mt["class_idx"] = ci
            metas.append(mt)
            idx += 1
    perm = rng.permutation(total)
    noisy, speech, noise = noisy[perm], speech[perm], noise[perm]
    metas = [metas[p] for p in perm]
    for i, mt in enumerate(metas):
        mt["index"] = i
    np.save(sdir / "noisy.npy", noisy)
    np.save(sdir / "speech.npy", speech)
    np.save(sdir / "noise.npy", noise)
    with open(sdir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(metas, f)
    print(f"[saved base v4] {split}: {total} clips ({noisy.nbytes/1e6:.1f} MB/arr)", flush=True)


def build_asr_4s_subset(pools: dict, n_per_cls: int = 20, seed: int = 11404) -> None:
    """Build 4.0s gold-transcript ASR evaluation set using short real test utterances."""
    ASR_DIR.mkdir(parents=True, exist_ok=True)
    if (ASR_DIR / "meta.json").exists():
        print("[skip] bench_v4_asr4s already exists", flush=True)
        return
    rng = np.random.default_rng(seed)
    te_sp = pools["speech"]["test"]
    far_rirs = pools["rirs"]["test"]["far"]
    near_rirs = pools["rirs"]["test"]["near"]
    # Pick short utterances (1.8s .. 4.0s) with real transcripts >= 4 words!
    short_utts = []
    for it in te_sp:
        txt = it.get("text", "")
        if len(txt.split()) < 4:
            continue
        info = sf.info(it["path"])
        if 1.8 <= info.duration <= 4.0:
            short_utts.append(it)
    print(f"[asr4s] found {len(short_utts)} gold-transcript test utts (1.8..4.0s)", flush=True)
    classes = ["loudspeaker_voice", "distant_voice", "single_bg_speaker"]
    total = len(classes) * n_per_cls
    noisy = np.zeros((total, ASR_LEN), dtype=np.float32)
    speech = np.zeros((total, ASR_LEN), dtype=np.float32)
    noise = np.zeros((total, ASR_LEN), dtype=np.float32)
    metas = []
    idx = 0
    for cls in classes:
        for k in tqdm(range(n_per_cls), desc=f"asr4s/{cls}", leave=False):
            snr_db = float([0.0, 3.0, 6.0][k % 3])
            bg_it = short_utts[int(rng.integers(0, len(short_utts)))]
            fg_cands = [it for it in te_sp if it["speaker"] != bg_it["speaker"]]
            fg_s, _ = make_speech_clip(fg_cands, ASR_LEN, rng, mode="natural")
            bg_raw = read_audio_16k(bg_it["path"])
            pad = max(0, ASR_LEN - len(bg_raw))
            bg_pad = np.pad(bg_raw, (pad // 2, pad - pad // 2))[:ASR_LEN].astype(np.float32)
            if cls == "loudspeaker_voice":
                bg_fx = apply_loudspeaker_voice(bg_pad, rng, SR)
            elif cls == "distant_voice" and far_rirs:
                rir = _load_rir(far_rirs[int(rng.integers(0, len(far_rirs)))], max_sec=1.0)
                bg_fx = signal.fftconvolve(bg_pad, rir, mode="full")[:ASR_LEN].astype(np.float32)
            else:
                bg_fx = bg_pad
            if near_rirs and rng.random() < 0.5:
                rir_f = _load_rir(near_rirs[int(rng.integers(0, len(near_rirs)))], max_sec=0.4)
                fg_s = signal.fftconvolve(fg_s, rir_f, mode="full")[:ASR_LEN].astype(np.float32)
            y, s_o, n_o = mix_at_active_snr(fg_s, bg_fx, snr_db=snr_db, target_active_rms=0.1)
            noisy[idx], speech[idx], noise[idx] = y, s_o, n_o
            metas.append({"class": cls, "snr_db": snr_db, "gold_text": bg_it["text"], "speaker": bg_it["speaker"]})
            idx += 1
    np.save(ASR_DIR / "noisy.npy", noisy)
    np.save(ASR_DIR / "speech.npy", speech)
    np.save(ASR_DIR / "noise.npy", noise)
    json.dump(metas, open(ASR_DIR / "meta.json", "w", encoding="utf-8"))
    print(f"[saved asr4s] {total} clips @ 4.0s with gold transcripts", flush=True)


def denoise_dir(sdir: Path, dname: str) -> None:
    out_p = sdir / f"denoised_{dname}.npy"
    if out_p.exists():
        print(f"[skip den] {sdir.name}/{dname}", flush=True)
        return
    noisy = np.load(sdir / "noisy.npy")
    out = np.zeros_like(noisy, dtype=np.float32)
    t0 = time.time()
    if dname == "dns64":
        from .denoisers import _load_dns64
        m = _load_dns64()
        bs = 16
        with torch.no_grad():
            for s in tqdm(range(0, len(noisy), bs), desc=f"den {sdir.name}/{dname}", leave=False):
                xb = torch.from_numpy(noisy[s : s + bs]).unsqueeze(1).float()
                out[s : s + bs] = m(xb).squeeze(1).cpu().numpy().astype(np.float32)[:, : noisy.shape[1]]
    elif dname == "df3_lim20":
        def _one(i: int):
            return i, deepfilternet_apply(noisy[i], SR, atten_lim_db=20.0)
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, y in tqdm(ex.map(_one, range(len(noisy))), total=len(noisy), desc=f"den {sdir.name}/{dname}", leave=False):
                out[i] = y
    elif dname in ("deepfilternet", "rnnoise", "noisereduce_stat"):
        def _one(i: int):
            return i, apply_denoiser(dname, noisy[i])
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, y in tqdm(ex.map(_one, range(len(noisy))), total=len(noisy), desc=f"den {sdir.name}/{dname}", leave=False):
                out[i] = y
    else:
        for i in tqdm(range(len(noisy)), desc=f"den {sdir.name}/{dname}", leave=False):
            out[i] = apply_denoiser(dname, noisy[i])
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(out_p, out)
    print(f"[saved den] {sdir.name}/{dname}: {len(out)} clips in {time.time()-t0:.1f}s", flush=True)


def load_v4(split: str, dname: str) -> dict:
    sdir = OUT_DIR / split
    return {
        "input": np.load(sdir / f"denoised_{dname}.npy"),
        "noisy": np.load(sdir / "noisy.npy"),
        "speech": np.load(sdir / "speech.npy"),
        "noise": np.load(sdir / "noise.npy"),
        "meta": json.load(open(sdir / "meta.json", "r", encoding="utf-8")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["deepfilternet", "df3_lim20", "dns64", "noisereduce_stat", "specsub_soft", "rnnoise"])
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    manifest = load_manifest()
    pools = _build_pools(manifest)
    build_base_split(pools, "train", idx_col=1, seed=11101)
    build_base_split(pools, "val", idx_col=2, seed=11202)
    build_base_split(pools, "test", idx_col=3, seed=11303)
    build_asr_4s_subset(pools, n_per_cls=20)
    if args.base_only:
        return
    for d in args.denoisers:
        for sp in ["train", "val", "test"]:
            denoise_dir(OUT_DIR / sp, d)
        denoise_dir(ASR_DIR, d)


if __name__ == "__main__":
    main()
