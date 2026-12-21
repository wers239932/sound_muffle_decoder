"""Phase 8: Background-voice recovery (distant reverberant voice, loudspeaker/PA, 2nd talker).

Builds `data/cache/bench_v2_bgvoice` (speaker-disjoint & noise-disjoint, 0 MB extra download):
  - 10 original classes (100 train / 20 val / 20 test each)
  - +3 background-voice classes (200 train / 40 val / 40 test each):
      * distant_voice      (far-field RIR, RT60 0.35-1.10s, negative DRR, air absorption)
      * loudspeaker_voice  (PA/megaphone/TV bandpass, horn resonance, tanh saturation, comp, echo)
      * single_bg_speaker  (dry close 2nd talker — worst-case speech-vs-speech!)
Evaluates:
  1. Zero-shot `exp7_clean` models on all 3 new bg-voice classes + babble + non-voice
  2. Retrained `exp8_bgvoice` models (same v3 Anti-Speech + Anti-Garbage + True-SDR + Wav-STFT loss)
  3. Exports honest common-scale listenable WAV demo bundles in `results/demo_bgvoice/`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .audio_utils import SR, frame_energy_db, log_spectral_distance, pearson_corr, si_sdr, stft_np
from .dataset import load_manifest, make_mixture
from .denoisers import apply_denoiser
from .exp3_conditions import _load_unet
from .exp6_antispeech_recovery import torch_abs_corr_sq, torch_speech_mag_leak
from .exp7_clean_noise import (
    decomp_np,
    gap_supp_db_np,
    torch_decomp_and_true_sdr_loss,
    torch_wav_stft_losses,
)
from .models import NoiseRecoverUNet, compute_stft_features, reconstruct_wav_from_cplx
from .train_eval import CPLX_SCALE, LOG_FLOOR, _raw_cplx_if_full, _target_stft

ROOT = Path(__file__).resolve().parents[1]
CACHE_V2 = ROOT / "data" / "cache" / "bench_v2_bgvoice"
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
DEMO_DIR = ROOT / "results" / "demo_bgvoice"

LENGTH = 2 * SR
SNR_CHOICES = [-5.0, 0.0, 5.0, 10.0, 15.0]
BG_VOICE_CLASSES = ["distant_voice", "loudspeaker_voice", "single_bg_speaker"]


def build_v2_base(manifest: dict, split: str, n_orig: int, n_bg: int, seed: int) -> None:
    sdir = CACHE_V2 / split
    sdir.mkdir(parents=True, exist_ok=True)
    if (sdir / "meta.json").exists() and (sdir / "noisy.npy").exists():
        print(f"[skip base v2] {split}")
        return
    rng = np.random.default_rng(seed)
    orig_classes = manifest["classes"]
    all_classes = orig_classes + BG_VOICE_CLASSES
    plan = [(c, n_bg if c in BG_VOICE_CLASSES else n_orig) for c in all_classes]
    total = sum(k for _, k in plan)
    noisy_arr = np.zeros((total, LENGTH), dtype=np.float32)
    speech_arr = np.zeros((total, LENGTH), dtype=np.float32)
    noise_arr = np.zeros((total, LENGTH), dtype=np.float32)
    metas = []
    idx = 0
    for ci, (cls, count) in enumerate(plan):
        for k in tqdm(range(count), desc=f"v2 {split}/{cls}", leave=False):
            snr_db = float(SNR_CHOICES[k % len(SNR_CHOICES)] + rng.uniform(-1.5, 1.5))
            if cls == "clean":
                snr_db = 100.0
            m = make_mixture(manifest, split=split, length=LENGTH, snr_db=snr_db, rng=rng, speech_mode="natural", force_class=cls)
            noisy_arr[idx] = m["noisy"]
            speech_arr[idx] = m["speech"]
            noise_arr[idx] = m["noise"]
            meta = dict(m["meta"])
            meta["class_idx"] = ci
            metas.append(meta)
            idx += 1
    perm = rng.permutation(total)
    noisy_arr, speech_arr, noise_arr = noisy_arr[perm], speech_arr[perm], noise_arr[perm]
    metas = [metas[p] for p in perm]
    for i, m in enumerate(metas):
        m["index"] = i
    np.save(sdir / "noisy.npy", noisy_arr)
    np.save(sdir / "speech.npy", speech_arr)
    np.save(sdir / "noise.npy", noise_arr)
    with open(sdir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(metas, f)
    print(f"[saved base v2] {split}: {total} clips ({noisy_arr.nbytes / 1e6:.1f} MB/arr)", flush=True)


def denoise_v2_split(split: str, dname: str) -> None:
    sdir = CACHE_V2 / split
    out_p = sdir / f"denoised_{dname}.npy"
    if out_p.exists():
        print(f"[skip denoise v2] {split}/{dname}")
        return
    noisy = np.load(sdir / "noisy.npy")
    out = np.zeros_like(noisy, dtype=np.float32)
    t0 = time.time()
    if dname == "dns64":
        from .denoisers import _load_dns64
        model = _load_dns64()
        bs = 16
        with torch.no_grad():
            for s in tqdm(range(0, len(noisy), bs), desc=f"v2 den {split}/{dname}", leave=False):
                xb = torch.from_numpy(noisy[s : s + bs]).unsqueeze(1).float()
                yb = model(xb).squeeze(1).cpu().numpy().astype(np.float32)
                out[s : s + bs] = yb[:, : noisy.shape[1]]
    elif dname in ("deepfilternet", "rnnoise", "noisereduce_stat"):
        from concurrent.futures import ThreadPoolExecutor
        def _one(i: int) -> tuple[int, np.ndarray]:
            return i, apply_denoiser(dname, noisy[i])
        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, y in tqdm(ex.map(_one, range(len(noisy))), total=len(noisy), desc=f"v2 den {split}/{dname}", leave=False):
                out[i] = y
    else:
        for i in tqdm(range(len(noisy)), desc=f"v2 den {split}/{dname}", leave=False):
            out[i] = apply_denoiser(dname, noisy[i])
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(out_p, out)
    print(f"[saved denoise v2] {split}/{dname}: {len(out)} clips in {time.time() - t0:.1f}s", flush=True)


def load_v2(split: str, dname: str) -> dict:
    sdir = CACHE_V2 / split
    with open(sdir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "input": np.load(sdir / f"denoised_{dname}.npy"),
        "noisy": np.load(sdir / "noisy.npy"),
        "speech": np.load(sdir / "speech.npy"),
        "noise": np.load(sdir / "noise.npy"),
        "meta": meta,
    }


@torch.no_grad()
def eval_v2_breakdown(model: NoiseRecoverUNet, dname: str, tag: str, batch_size: int = 32) -> tuple[pd.DataFrame, np.ndarray]:
    model.eval()
    te = load_v2("test", dname)
    inp, sp, nz, meta = te["input"], te["speech"], te["noise"], te["meta"]
    preds_l = []
    for s in range(0, len(inp), batch_size):
        xb = torch.from_numpy(inp[s : s + batch_size])
        feats, sx = compute_stft_features(xb, "full", log_floor=LOG_FLOOR)
        rcx = _raw_cplx_if_full(sx, "full")
        _, pcx = model(feats, raw_cplx_256=rcx)
        preds_l.append(reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=inp.shape[1]).cpu().numpy())
    preds = np.concatenate(preds_l, axis=0)

    rows = []
    for i, m in enumerate(meta):
        if m["class"] == "clean":
            continue
        en, es, eg, sdr = decomp_np(preds[i], sp[i], nz[i])
        sn = si_sdr(preds[i], nz[i])
        ss = si_sdr(preds[i], sp[i])
        env = pearson_corr(frame_energy_db(preds[i]), frame_energy_db(nz[i]))
        lsd = log_spectral_distance(np.abs(stft_np(preds[i]))[:256], np.abs(stft_np(nz[i]))[:256])
        cls = m["class"]
        if cls in BG_VOICE_CLASSES or cls == "babble":
            bucket = cls
        else:
            bucket = "non_voice"
        rows.append({
            "denoiser": dname, "model": tag, "bucket": bucket, "class": cls, "snr_db": m["snr_db"],
            "N%": en, "S%": es, "Garb%": eg, "SDR": sdr, "SI_SDR_n": sn, "N>S": 100.0 * (sn > ss),
            "r_n": pearson_corr(preds[i], nz[i]), "r_s": abs(pearson_corr(preds[i], sp[i])),
            "env_r": env, "LSD": lsd,
        })
    return pd.DataFrame(rows), preds


def train_v2_model(dname: str, epochs: int = 10, batch_size: int = 32, base_ch: int = 16, lr: float = 1.5e-3, crop_len: int = 16000) -> NoiseRecoverUNet:
    torch.manual_seed(42)
    np.random.seed(42)
    tr = load_v2("train", dname)
    va = load_v2("val", dname)

    model = NoiseRecoverUNet(in_ch=5, base_ch=base_ch, dropout=0.05)
    ws_p = CKPT_DIR / f"exp7_clean_unet_{dname}.pt"
    if not ws_p.exists():
        ws_p = CKPT_DIR / f"exp4_spec_unet_{dname}.pt"
    if ws_p.exists():
        ck = torch.load(ws_p, map_location="cpu", weights_only=True)
        if ck["base_ch"] == base_ch:
            model.load_state_dict(ck["state_dict"])
            print(f"  [warm-start] {ws_p.name}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    tr_dl = DataLoader(TensorDataset(torch.from_numpy(tr["input"]), torch.from_numpy(tr["speech"]), torch.from_numpy(tr["noise"])), batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(TensorDataset(torch.from_numpy(va["input"]), torch.from_numpy(va["speech"]), torch.from_numpy(va["noise"])), batch_size=batch_size, shuffle=False)

    best_score = -1e9
    best_state = None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_sum = 0.0
        n_tr = 0
        for x, s, n in tr_dl:
            if crop_len > 0 and x.shape[1] > crop_len:
                st = int(torch.randint(0, x.shape[1] - crop_len + 1, (1,)).item())
                x, s, n = x[:, st : st + crop_len], s[:, st : st + crop_len], n[:, st : st + crop_len]
            feats, sx = compute_stft_features(x, "full", log_floor=LOG_FLOOR)
            rcx = _raw_cplx_if_full(sx, "full")
            tlm, tcx = _target_stft(n)
            _, spec_s = compute_stft_features(s, "mag_only", log_floor=LOG_FLOOR)
            _, spec_n = compute_stft_features(n, "mag_only", log_floor=LOG_FLOOR)

            opt.zero_grad(set_to_none=True)
            plm, pcx = model(feats, raw_cplx_256=rcx)
            wh = reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=x.shape[1])

            l_mag = F.l1_loss(plm, tlm)
            l_cplx = F.l1_loss(pcx, tcx) * 2.0
            l_sdr, g_frac = torch_decomp_and_true_sdr_loss(wh, n, s)
            l_wlm, l_wenv = torch_wav_stft_losses(wh, n)
            l_sp_c = torch_abs_corr_sq(wh, s)
            l_sp_b = torch_speech_mag_leak(pcx, spec_s[:, :256, :], spec_n[:, :256, :])
            is_clean = ((n ** 2).sum(dim=-1) < 1e-8)
            l_clean = (wh[is_clean] ** 2).mean() * 40.0 if is_clean.any() else x.new_tensor(0.0)

            loss = 0.3 * l_mag + l_cplx + 0.4 * l_sdr + 3.0 * g_frac + 1.2 * l_wlm + 0.6 * l_wenv + 8.0 * l_sp_c + 2.0 * l_sp_b + l_clean
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item()) * len(x)
            n_tr += len(x)
        sched.step()

        model.eval()
        ens, ess, egs, sdrs, lsds = [], [], [], [], []
        with torch.no_grad():
            for x, s, n in va_dl:
                feats, sx = compute_stft_features(x, "full", log_floor=LOG_FLOOR)
                rcx = _raw_cplx_if_full(sx, "full")
                _, pcx = model(feats, raw_cplx_256=rcx)
                wh = reconstruct_wav_from_cplx(pcx * CPLX_SCALE, length=x.shape[1]).cpu().numpy()
                s_np, n_np = s.cpu().numpy(), n.cpu().numpy()
                for i in range(len(wh)):
                    if np.mean(n_np[i] ** 2) < 1e-8:
                        continue
                    en, es, eg, sdr = decomp_np(wh[i], s_np[i], n_np[i])
                    ens.append(en); ess.append(es); egs.append(eg); sdrs.append(sdr)
                    lsds.append(log_spectral_distance(np.abs(stft_np(wh[i]))[:256], np.abs(stft_np(n_np[i]))[:256]))
        m_en, m_es, m_eg, m_sdr, m_lsd = map(float, (np.mean(ens), np.mean(ess), np.mean(egs), np.mean(sdrs), np.mean(lsds)))
        score = m_sdr + 0.08 * m_en - 0.12 * m_es - 0.05 * m_eg - 0.25 * m_lsd
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"    ep {ep:2d}/{epochs}: loss={tr_sum/max(n_tr,1):.3f} | N={m_en:4.1f}% S={m_es:4.1f}% G={m_eg:4.1f}% | SDR={m_sdr:+.2f}dB LSD={m_lsd:.2f} ({time.time()-t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    out_p = CKPT_DIR / f"exp8_bgvoice_unet_{dname}.pt"
    torch.save({"state_dict": model.state_dict(), "input_mode": "full", "base_ch": base_ch}, out_p)
    return model


def _save_wav(path: Path, x: np.ndarray, scale: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x.astype(np.float32) * scale, -0.99, 0.99), SR)


def export_bgvoice_demos(denoisers: list[str], preds_old: dict[str, np.ndarray], preds_new: dict[str, np.ndarray]) -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    base = load_v2("test", denoisers[0])
    meta = base["meta"]
    picks = []
    for cls in BG_VOICE_CLASSES:
        cands = [i for i, m in enumerate(meta) if m["class"] == cls and -1.0 <= m["snr_db"] <= 6.0 and m["speech_coverage"] >= 0.65]
        if cands:
            picks.append((cls, cands[0]))

    for cls, idx in picks:
        m = meta[idx]
        sp, nz, mix = base["speech"][idx], base["noise"][idx], base["noisy"][idx]
        pdir = DEMO_DIR / f"{cls}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir.mkdir(parents=True, exist_ok=True)
        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        cscale = 0.85 / pk
        _save_wav(pdir / "01_speech_fg_clean.wav", sp, cscale)
        _save_wav(pdir / "02_bg_voice_true.wav", nz, cscale)
        _save_wav(pdir / "03_noisy_mix.wav", mix, cscale)

        lines = [
            f"BG-Voice Demo: {cls} | SNR={m['snr_db']:+.2f} dB | fg_speaker={m['speaker']} | cov={m['speech_coverage']:.0%}",
            "ALL WAVs share the SAME honest common gain scale (no fake peak-blast!).",
            f"{'Denoiser':16s} | {'Model':10s} | {'N%':>5s} | {'S_fg%':>5s} | {'Garb%':>5s} | {'SDR':>6s} | {'env_r':>5s} | {'LSD':>5s}",
            "-" * 78,
        ]
        for d in denoisers:
            den = load_v2("test", d)["input"][idx]
            _save_wav(pdir / f"04_denoised_{d}.wav", den, cscale)
            for tag, pdict, fn in [
                ("e7_zerosht", preds_old, f"05_exp7_zeroshot_{d}.wav"),
                ("e8_trained", preds_new, f"06_exp8_bgvoice_{d}.wav"),
            ]:
                w = pdict[d][idx]
                _save_wav(pdir / fn, w, cscale)
                en, es, eg, sdr = decomp_np(w, sp, nz)
                env = pearson_corr(frame_energy_db(w), frame_energy_db(nz))
                lsd = log_spectral_distance(np.abs(stft_np(w))[:256], np.abs(stft_np(nz))[:256])
                lines.append(f"{d:16s} | {tag:10s} | {en:5.1f} | {es:5.1f} | {eg:5.1f} | {sdr:+5.1f} | {env:5.2f} | {lsd:5.1f}")
        txt = "\n".join(lines) + "\n"
        (pdir / "README.txt").write_text(txt, encoding="utf-8")
        print("\n" + txt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["noisereduce_stat", "specsub_soft", "deepfilternet", "dns64"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--base-ch", type=int, default=16)
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    build_v2_base(manifest, "train", n_orig=100, n_bg=200, seed=4101)
    build_v2_base(manifest, "val", n_orig=20, n_bg=40, seed=4202)
    build_v2_base(manifest, "test", n_orig=20, n_bg=40, seed=4303)

    for d in args.denoisers:
        for sp in ["train", "val", "test"]:
            denoise_v2_split(sp, d)

    all_dfs = []
    preds_old, preds_new = {}, {}

    for d in args.denoisers:
        print(f"\n=== [Exp8] {d}: Zero-shot exp7 -> Retrain exp8 (bg_voice) ===", flush=True)
        e7_p = CKPT_DIR / f"exp7_clean_unet_{d}.pt"
        if e7_p.exists():
            m_old, _ = _load_unet(e7_p)
            df_old, po = eval_v2_breakdown(m_old, d, "exp7_zeroshot")
            all_dfs.append(df_old)
            preds_old[d] = po
            print("  Zero-shot exp7:")
            print(df_old.groupby("bucket")[["N%", "S%", "Garb%", "SDR", "N>S", "env_r", "LSD"]].mean().round(2).to_string())

        m_new = train_v2_model(d, epochs=args.epochs, base_ch=args.base_ch)
        df_new, pn = eval_v2_breakdown(m_new, d, "exp8_bgvoice")
        all_dfs.append(df_new)
        preds_new[d] = pn
        print("  Trained exp8 (with bg_voice):")
        print(df_new.groupby("bucket")[["N%", "S%", "Garb%", "SDR", "N>S", "env_r", "LSD"]].mean().round(2).to_string())

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(METRICS_DIR / "exp8_bgvoice_rows.csv", index=False)
    summ = df_all.groupby(["denoiser", "model", "bucket"])[["N%", "S%", "Garb%", "SDR", "N>S", "r_n", "r_s", "env_r", "LSD"]].mean().round(2)
    summ.to_csv(METRICS_DIR / "exp8_bgvoice_summary.csv")
    print("\n=== FULL EXP8 SUMMARY ===")
    print(summ.to_string())
    export_bgvoice_demos(args.denoisers, preds_old, preds_new)


if __name__ == "__main__":
    main()
