"""Phase 9: Fixed non-saturating loss + Two-Stage Speech-Subtractor -> BiGRU Residual Cleaner.

Directly tests & fixes ALL findings from Phase 8 diagnostics:
  1. Always logs `denoised_in` AND `oracle_sub = denoised_in - alpha * s_fg` ceilings!
  2. Fixes conflicting `log-mag L1` on `wav_hat` & saturating `g_frac` (via `src/losses.py`).
  3. Fixes `12x` gain cap via smooth log-polar mask spanning `[-52 dB, +39 dB]`.
  4. Splits DF3/DNS64 into focused `bg_voice` mode (`single_bg_speaker`, `babble`,
     `distant_voice`, `loudspeaker_voice`, `clean`) vs `non_voice` mode (no dry 2nd talker).
  5. Compares `NoiseRecoverUNet(log_gain)` vs `SingleStageGRUUNet` vs `TwoStageBGVoiceNet`.
  6. Reports `N% / S_fg% / Garb%`, `SDR_true`, `SI_SDR_n`, `N>S`, `env_r`, `gap_supp_dB`,
     `LSD`, `STOI`, `clean_gap_dB`, and SNR-bucket breakdown (`<0`, `0..6`, `>=6 dB`).
  7. Generates a small steady-state reverb test set (`test_steady`, fixed cold-start!)
     so we validate both apples-to-apples on `bench_v2_bgvoice/test` AND real reverb tail.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .audio_utils import SR
from .bg_voice_fx import apply_fg_room_reverb
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser
from .exp3_conditions import _load_unet
from .exp8_bg_voice import BG_VOICE_CLASSES, CACHE_V2, load_v2
from .losses import compute_noise_loss
from .metrics_extra import (
    clean_gap_from_df,
    decomp_np,
    evaluate_predictions_df,
    oracle_sub_np,
    save_honest_wav,
    summarize_metrics_df,
)
from .models import (
    NoiseRecoverUNet,
    SingleStageGRUUNet,
    TwoStageBGVoiceNet,
    compute_stft_features,
    reconstruct_wav_from_cplx,
)
from .train_eval import CPLX_SCALE, LOG_FLOOR, _raw_cplx_if_full

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
PREDS_DIR = ROOT / "results" / "preds"
DEMO_DIR = ROOT / "results" / "demo_phase9"
STEADY_DIR = ROOT / "data" / "cache" / "bench_v3_steady_test"

LENGTH = 2 * SR


def filter_subset(data: dict, mode: str) -> dict:
    """Filter dataset dict by task mode: 'bg_voice', 'non_voice', or 'all'."""
    meta = data["meta"]
    if mode == "bg_voice":
        keep = [
            i for i, m in enumerate(meta)
            if m["class"] in BG_VOICE_CLASSES or m["class"] in ("babble", "clean")
        ]
    elif mode == "non_voice":
        keep = [
            i for i, m in enumerate(meta)
            if m["class"] not in ("single_bg_speaker", "babble", "distant_voice")
        ]
    elif mode == "all":
        keep = list(range(len(meta)))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    idx = np.array(keep, dtype=np.int64)
    return {
        "input": data["input"][idx],
        "noisy": data["noisy"][idx],
        "speech": data["speech"][idx],
        "noise": data["noise"][idx],
        "meta": [meta[i] for i in keep],
    }


def build_model(arch: str, base_ch: int = 16) -> torch.nn.Module:
    if arch == "unet_log":
        return NoiseRecoverUNet(in_ch=5, base_ch=base_ch, dropout=0.05, use_log_gain=True)
    if arch == "single_gru":
        return SingleStageGRUUNet(base_ch=base_ch, dropout=0.05, n_dp_blocks=2, add_scale=0.05)
    if arch == "two_stage":
        return TwoStageBGVoiceNet(
            base_ch=base_ch, dropout=0.05,
            n_dp_blocks_s1=1, n_dp_blocks_s2=2, add_scale=0.05,
        )
    raise ValueError(f"Unknown arch: {arch}")


def forward_model(model: torch.nn.Module, arch: str, xb: torch.Tensor) -> dict[str, torch.Tensor]:
    if arch == "unet_log":
        feats, sx = compute_stft_features(xb, "full", log_floor=LOG_FLOOR)
        rcx = _raw_cplx_if_full(sx, "full")
        plm, pcx = model(feats, raw_cplx_256=rcx)
        wav_n = reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=xb.shape[1])
        return {"wav_n": wav_n, "cplx_n": pcx * CPLX_SCALE, "log_mag_n": plm}
    return model(xb)


@torch.no_grad()
def predict_array(model: torch.nn.Module, arch: str, inp: np.ndarray, batch_size: int = 24) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        res = forward_model(model, arch, xb)
        outs.append(res["wav_n"].cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def predict_legacy_unet(ckpt_path: Path, inp: np.ndarray, batch_size: int = 32) -> np.ndarray:
    m, _ = _load_unet(ckpt_path)
    m.eval()
    outs = []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        feats, sx = compute_stft_features(xb, "full", log_floor=LOG_FLOOR)
        rcx = _raw_cplx_if_full(sx, "full")
        _, pcx = m(feats, raw_cplx_256=rcx)
        outs.append(reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=xb.shape[1]).cpu().numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def save_phase9_ckpt(path: Path, model: torch.nn.Module, arch: str, base_ch: int, mode: str, denoiser: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": arch,
            "base_ch": base_ch,
            "mode": mode,
            "denoiser": denoiser,
        },
        path,
    )


def load_phase9_ckpt(path: Path) -> tuple[torch.nn.Module, str, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = ck["arch"]
    m = build_model(arch, base_ch=ck["base_ch"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, arch, ck


def train_one(
    denoiser: str,
    arch: str = "two_stage",
    mode: str = "bg_voice",
    epochs: int = 12,
    batch_size: int = 16,
    base_ch: int = 12,
    lr: float = 1.5e-3,
    crop_len: int = 32000,
    w_garb_abs: float = 0.65,
    w_sp_abs: float = 2.5,
    w_sp_corr: float = 3.0,
    w_sp_bin: float = 1.0,
    w_nmse: float = 2.0,
    w_sdr: float = 0.25,
    w_clean: float = 2.0,
    seed: int = 42,
    tag_suffix: str = "",
) -> tuple[torch.nn.Module, Path]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = filter_subset(load_v2("train", denoiser), mode)
    va = filter_subset(load_v2("val", denoiser), mode)
    print(
        f"\n=== [Exp9] {denoiser} | arch={arch} | mode={mode} | "
        f"train={len(tr['input'])} val={len(va['input'])} | b={base_ch} ep={epochs} bs={batch_size} crop={crop_len} ===",
        flush=True,
    )

    model = build_model(arch, base_ch=base_ch)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  params={n_par/1e3:.1f}k | lr={lr:.1e}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_dl = DataLoader(
        TensorDataset(torch.from_numpy(tr["input"]), torch.from_numpy(tr["speech"]), torch.from_numpy(tr["noise"])),
        batch_size=batch_size,
        shuffle=True,
    )

    best_score = -1e9
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        sums = {"loss": 0.0, "nmse": 0.0, "garb": 0.0, "sp_abs": 0.0, "clean": 0.0, "s1": 0.0}
        n_tr = 0
        for x, s, n in tr_dl:
            if 0 < crop_len < x.shape[1]:
                st = int(torch.randint(0, x.shape[1] - crop_len + 1, (1,)).item())
                x, s, n = x[:, st : st + crop_len], s[:, st : st + crop_len], n[:, st : st + crop_len]
            opt.zero_grad(set_to_none=True)
            out = forward_model(model, arch, x)
            loss, st_d = compute_noise_loss(
                out["wav_n"],
                n,
                s,
                out["cplx_n"],
                pred_logmag=out.get("log_mag_n"),
                s_hat=out.get("wav_s"),
                w_nmse=w_nmse,
                w_sdr=w_sdr,
                w_garb_abs=w_garb_abs,
                w_sp_abs=w_sp_abs,
                w_sp_corr=w_sp_corr,
                w_sp_bin=w_sp_bin,
                w_clean=w_clean,
                w_stage1_s=1.0 if "wav_s" in out else 0.0,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            bs_cur = len(x)
            for k in sums:
                sums[k] += st_d[k] * bs_cur
            n_tr += bs_cur
        sched.step()

        # Full validation evaluation (including clean_rms penalty so loud clean is NEVER selected!)
        va_preds = predict_array(model, arch, va["input"], batch_size=max(batch_size, 24))
        ens, ess, egs, sdrs, rns = [], [], [], [], []
        clean_rms = []
        noisy_rms = []
        for i, m in enumerate(va["meta"]):
            rp_db = float(20.0 * np.log10(np.sqrt(np.mean(va_preds[i] ** 2)) + 1e-8))
            if m["class"] == "clean":
                clean_rms.append(rp_db)
                continue
            noisy_rms.append(rp_db)
            en, es, eg, sdr = decomp_np(va_preds[i], va["speech"][i], va["noise"][i])
            ens.append(en); ess.append(es); egs.append(eg); sdrs.append(sdr)
            v = va["noise"][i] - va["noise"][i].mean()
            y = va_preds[i] - va_preds[i].mean()
            rns.append(float(np.dot(y, v) / (np.linalg.norm(y) * np.linalg.norm(v) + 1e-12)))
        m_en, m_es, m_eg, m_sdr, m_rn = map(float, (np.mean(ens), np.mean(ess), np.mean(egs), np.mean(sdrs), np.mean(rns)))
        cg = float(np.mean(noisy_rms) - np.mean(clean_rms)) if clean_rms else 20.0
        # Honest selection: reward SDR + N% + r_n, penalize S%, Garb%, and poor clean_gap (<15 dB)
        clean_pen = max(0.0, 15.0 - cg) * 0.25
        score = m_sdr + 0.06 * m_en + 2.0 * m_rn - 0.14 * m_es - 0.04 * m_eg - clean_pen
        is_best = score > best_score
        if is_best:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 2 == 0 or ep == epochs or is_best:
            star = "*" if is_best else " "
            print(
                f"  {star} ep {ep:2d}/{epochs}: loss={sums['loss']/n_tr:.2f} (nmse={sums['nmse']/n_tr:.2f} g={sums['garb']/n_tr:.2f} s1={sums['s1']/n_tr:.2f}) | "
                f"N={m_en:4.1f}% S={m_es:4.1f}% G={m_eg:4.1f}% | SDR={m_sdr:+.2f} r_n={m_rn:.2f} cgap={cg:+.1f}dB | sc={score:+.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    name = f"exp9_{arch}_{mode}_{denoiser}{tag_suffix}.pt"
    out_p = CKPT_DIR / name
    save_phase9_ckpt(out_p, model, arch, base_ch, mode, denoiser)
    print(f"  [saved] {out_p.name} (best_ep={best_ep}, val_score={best_score:+.2f})", flush=True)
    return model, out_p


def ensure_steady_test_set(denoisers: list[str], n_bg: int = 30, n_nv: int = 10, seed: int = 9303) -> None:
    """Generate a held-out test set with steady-state reverb (no cold-start) + optional mild fg reverb."""
    STEADY_DIR.mkdir(parents=True, exist_ok=True)
    if not (STEADY_DIR / "meta.json").exists():
        manifest = load_manifest()
        rng = np.random.default_rng(seed)
        classes_bg = BG_VOICE_CLASSES + ["babble"]
        classes_nv = ["env_broadband", "urban_motor", "alarm_tonal", "transient_impulse", "clean"]
        plan = [(c, n_bg) for c in classes_bg] + [(c, n_nv) for c in classes_nv]
        total = sum(k for _, k in plan)
        noisy_arr = np.zeros((total, LENGTH), dtype=np.float32)
        speech_arr = np.zeros((total, LENGTH), dtype=np.float32)
        noise_arr = np.zeros((total, LENGTH), dtype=np.float32)
        metas = []
        snr_choices = [0.0, 4.0, 8.0, 12.0]  # realistic background-under-speech range!
        idx = 0
        for cls, cnt in plan:
            for k in tqdm(range(cnt), desc=f"steady/{cls}", leave=False):
                snr_db = 100.0 if cls == "clean" else float(snr_choices[k % len(snr_choices)] + rng.uniform(-1.0, 1.0))
                m = make_mixture(manifest, "test", LENGTH, snr_db=snr_db, rng=rng, speech_mode="natural", force_class=cls)
                noisy_arr[idx] = m["noisy"]
                speech_arr[idx] = m["speech"]
                noise_arr[idx] = m["noise"]
                meta = dict(m["meta"])
                meta["index"] = idx
                metas.append(meta)
                idx += 1
        np.save(STEADY_DIR / "noisy.npy", noisy_arr)
        np.save(STEADY_DIR / "speech.npy", speech_arr)
        np.save(STEADY_DIR / "noise.npy", noise_arr)
        with open(STEADY_DIR / "meta.json", "w", encoding="utf-8") as f:
            json.dump(metas, f)
        print(f"[saved steady base] {total} clips", flush=True)

    noisy = np.load(STEADY_DIR / "noisy.npy")
    for d in denoisers:
        out_p = STEADY_DIR / f"denoised_{d}.npy"
        if out_p.exists():
            continue
        t0 = time.time()
        out = np.zeros_like(noisy, dtype=np.float32)
        if d == "dns64":
            from .denoisers import _load_dns64
            dm = _load_dns64()
            with torch.no_grad():
                for s in range(0, len(noisy), 16):
                    xb = torch.from_numpy(noisy[s : s + 16]).unsqueeze(1).float()
                    out[s : s + 16] = dm(xb).squeeze(1).cpu().numpy().astype(np.float32)[:, :LENGTH]
        else:
            for i in tqdm(range(len(noisy)), desc=f"steady den/{d}", leave=False):
                out[i] = apply_denoiser(d, noisy[i])
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        np.save(out_p, out)
        print(f"[saved steady den] {d}: {len(out)} clips in {time.time()-t0:.1f}s", flush=True)


def load_steady_test(denoiser: str) -> dict:
    with open(STEADY_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "input": np.load(STEADY_DIR / f"denoised_{denoiser}.npy"),
        "noisy": np.load(STEADY_DIR / "noisy.npy"),
        "speech": np.load(STEADY_DIR / "speech.npy"),
        "noise": np.load(STEADY_DIR / "noise.npy"),
        "meta": meta,
    }


def export_phase9_demos(denoiser: str, data: dict, preds_map: dict[str, np.ndarray], out_subdir: str = "v2") -> None:
    meta = data["meta"]
    picks = []
    for cls in BG_VOICE_CLASSES + ["babble"]:
        cands = [i for i, m in enumerate(meta) if m["class"] == cls and 0.0 <= m["snr_db"] <= 8.0 and m.get("speech_coverage", 1.0) >= 0.6]
        if cands:
            picks.append((cls, cands[0]))
    for cls, idx in picks:
        m = meta[idx]
        sp, nz, mix, den = data["speech"][idx], data["noise"][idx], data["noisy"][idx], data["input"][idx]
        pdir = DEMO_DIR / out_subdir / denoiser / f"{cls}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir.mkdir(parents=True, exist_ok=True)
        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        cscale = 0.85 / pk
        save_honest_wav(pdir / "01_speech_fg_clean.wav", sp, cscale)
        save_honest_wav(pdir / "02_bg_voice_true.wav", nz, cscale)
        save_honest_wav(pdir / "03_noisy_mix.wav", mix, cscale)
        save_honest_wav(pdir / "04_denoised_in.wav", den, cscale)
        lines = [
            f"Phase 9 Demo ({out_subdir}/{denoiser}): {cls} | SNR={m['snr_db']:+.2f} dB | spk={m['speaker']}",
            "ALL primary WAVs share ONE honest common gain scale. (*_cap12dB capped max +12 dB.)",
            f"{'Model':18s} | {'N%':>5s} | {'S_fg%':>5s} | {'Garb%':>5s} | {'SDR':>6s}",
            "-" * 52,
        ]
        for k, (tag, arr) in enumerate(preds_map.items(), start=5):
            w = arr[idx]
            save_honest_wav(pdir / f"{k:02d}_{tag}.wav", w, cscale)
            save_honest_wav(pdir / f"{k:02d}_{tag}_cap12dB.wav", w, cscale, max_boost_db=12.0)
            en, es, eg, sdr = decomp_np(w, sp, nz)
            lines.append(f"{tag:18s} | {en:5.1f} | {es:5.1f} | {eg:5.1f} | {sdr:+5.1f}")
        (pdir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def eval_suite(
    denoiser: str,
    models_dict: dict[str, tuple[torch.nn.Module, str]],
    data: dict,
    dataset_name: str,
    subset_mode: str = "bg_voice",
    compute_stoi: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    sub = filter_subset(data, subset_mode)
    den, sp, nz, meta = sub["input"], sub["speech"], sub["noise"], sub["meta"]

    preds_map: dict[str, np.ndarray] = {}
    preds_map["denoised_in"] = den
    preds_map["oracle_sub"] = np.stack([oracle_sub_np(den[i], sp[i]) for i in range(len(den))], axis=0)

    if dataset_name == "bench_v2_test":
        for tag, ck_name in [("exp7_clean", f"exp7_clean_unet_{denoiser}.pt"), ("exp8_bgvoice", f"exp8_bgvoice_unet_{denoiser}.pt")]:
            cp = CKPT_DIR / ck_name
            if cp.exists():
                preds_map[tag] = predict_legacy_unet(cp, den)
    else:
        for tag, ck_name in [("exp7_clean", f"exp7_clean_unet_{denoiser}.pt"), ("exp8_bgvoice", f"exp8_bgvoice_unet_{denoiser}.pt")]:
            cp = CKPT_DIR / ck_name
            if cp.exists():
                preds_map[tag] = predict_legacy_unet(cp, den)

    for tag, (m, arch) in models_dict.items():
        preds_map[tag] = predict_array(m, arch, den)

    dfs = []
    for tag, parr in preds_map.items():
        df_t = evaluate_predictions_df(parr, sp, nz, meta, denoiser=denoiser, model_tag=tag, compute_stoi=compute_stoi)
        df_t["dataset"] = dataset_name
        dfs.append(df_t)
        cg = clean_gap_from_df(df_t)
        df_t["clean_gap_db"] = cg
    return pd.concat(dfs, ignore_index=True), preds_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["deepfilternet", "noisereduce_stat", "specsub_soft", "dns64"])
    parser.add_argument("--archs", nargs="+", default=["two_stage"])
    parser.add_argument("--mode", default="bg_voice", choices=["bg_voice", "non_voice", "all"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--base-ch", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-len", type=int, default=32000)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument("--skip-steady", action="store_true")
    parser.add_argument("--skip-stoi", action="store_true")
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_steady:
        ensure_steady_test_set(args.denoisers)

    all_dfs = []
    for d in args.denoisers:
        models_dict: dict[str, tuple[torch.nn.Module, str]] = {}
        for arch in args.archs:
            ck_p = CKPT_DIR / f"exp9_{arch}_{args.mode}_{d}{args.tag_suffix}.pt"
            if args.eval_only and ck_p.exists():
                m, a, _ = load_phase9_ckpt(ck_p)
                print(f"[loaded] {ck_p.name}")
            else:
                m, ck_p = train_one(
                    denoiser=d,
                    arch=arch,
                    mode=args.mode,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    base_ch=args.base_ch,
                    lr=args.lr,
                    crop_len=args.crop_len,
                    tag_suffix=args.tag_suffix,
                )
                a = arch
            models_dict[f"e9_{arch}{args.tag_suffix}"] = (m, a)

        # Evaluate apples-to-apples on bench_v2_bgvoice/test
        v2_te = load_v2("test", d)
        df_v2, pmap_v2 = eval_suite(
            d, models_dict, v2_te, dataset_name="bench_v2_test",
            subset_mode=args.mode, compute_stoi=(not args.skip_stoi),
        )
        all_dfs.append(df_v2)
        summ_v2 = summarize_metrics_df(df_v2, ["model", "bucket"])
        print(f"\n--- {d} | bench_v2_test ({args.mode}) ---")
        print(summ_v2.to_string())
        for tag in models_dict:
            cgap = float(df_v2[df_v2["model"] == tag]["clean_gap_db"].iloc[0])
            print(f"  clean_gap({tag}) = {cgap:+.1f} dB")
        export_phase9_demos(d, filter_subset(v2_te, args.mode), pmap_v2, out_subdir=f"v2_{args.mode}")

        # Save prediction arrays of new models for downstream ASR/analysis
        for tag, parr in pmap_v2.items():
            if tag.startswith("e9_"):
                np.save(PREDS_DIR / f"exp9_{tag}_{args.mode}_{d}_v2test.npy", parr.astype(np.float32))

        if not args.skip_steady:
            st_te = load_steady_test(d)
            df_st, pmap_st = eval_suite(
                d, models_dict, st_te, dataset_name="bench_v3_steady",
                subset_mode=args.mode, compute_stoi=(not args.skip_stoi),
            )
            all_dfs.append(df_st)
            print(f"\n--- {d} | bench_v3_steady (no cold-start, SNR 0..12 dB, {args.mode}) ---")
            print(summarize_metrics_df(df_st, ["model", "bucket"]).to_string())
            print(f"\n--- {d} | bench_v3_steady by SNR bucket ---")
            print(summarize_metrics_df(df_st, ["model", "snr_bucket"]).to_string())
            export_phase9_demos(d, filter_subset(st_te, args.mode), pmap_st, out_subdir=f"steady_{args.mode}")

    df_all = pd.concat(all_dfs, ignore_index=True)
    stem = f"exp9_{args.mode}{args.tag_suffix}"
    df_all.to_csv(METRICS_DIR / f"{stem}_rows.csv", index=False)
    summ_all = summarize_metrics_df(df_all, ["dataset", "denoiser", "model", "bucket"])
    summ_all.to_csv(METRICS_DIR / f"{stem}_summary.csv")
    print(f"\n=== Saved {stem}_summary.csv & _rows.csv ===", flush=True)


if __name__ == "__main__":
    main()
