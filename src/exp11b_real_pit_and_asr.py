"""Phase 11B/C: Scaled Real-World PIT Separator + Non-Voice Specialist + Whisper ASR WER.

Trains on `bench_v4_real` (LibriSpeech train-clean-100 + OpenSLR SLR28 real RIRs +
DEMAND 16k scene-disjoint noises + ESC-50 + 50% fg room reverb + steady-state pre-roll):
  1. Scaled `BGVoicePITSeparator` (b=16, dp=3, ~330k params) across:
     deepfilternet, df3_lim20 (realistic 20 dB cap!), dns64, noisereduce_stat,
     specsub_soft, rnnoise.
  2. Compares OLD `exp9b` (synthetic RIR + dev-clean) vs NEW `exp11b` (real RIR + tc100 + DEMAND)
     apples-to-apples on the exact same held-out 12 test speakers!
  3. Dedicated `non_voice` specialist (`SingleStageGRUUNet`) for DF3/DNS64 (DEMAND + ESC-50 +
     loudspeaker_voice + clean, zero dry `single_bg_speaker` poisoning!).
  4. Runs real **Whisper `base.en` WER/CER** on `bench_v4_asr4s` (4.0s gold LibriSpeech transcripts!).
  5. Exports honest common-scale WAV demos in `results/demo_phase11_real/`.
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

from .asr_eval import evaluate_asr_table
from .audio_utils import SR
from .exp9_two_stage_bgvoice import build_model, forward_model, predict_array, save_phase9_ckpt
from .exp9b_pit_separator import hybrid_pit_loss, load_pit_ckpt, pick_bg_predictions, predict_stems
from .losses import compute_noise_loss
from .metrics_extra import (
    clean_gap_from_df,
    decomp_np,
    evaluate_predictions_df,
    oracle_sub_np,
    save_honest_wav,
    summarize_metrics_df,
)
from .models import BGVoicePITSeparator
from .prepare_bench_v4_real import ASR_DIR, load_v4

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
PREDS_DIR = ROOT / "results" / "preds"
DEMO_DIR = ROOT / "results" / "demo_phase11_real"

BG_SET = {"distant_voice", "loudspeaker_voice", "single_bg_speaker", "babble", "clean"}
NV_SET = {"demand_ambient", "esc50_events", "loudspeaker_voice", "clean"}


def _subset(data: dict, keep_set: set[str]) -> dict:
    idx = np.array([i for i, m in enumerate(data["meta"]) if m["class"] in keep_set], dtype=np.int64)
    return {
        "input": data["input"][idx],
        "noisy": data["noisy"][idx],
        "speech": data["speech"][idx],
        "noise": data["noise"][idx],
        "meta": [data["meta"][i] for i in idx],
    }


def _export_real_demos(denoiser: str, sub: dict, pmap: dict[str, np.ndarray], subdir: str = "real_pit") -> None:
    meta = sub["meta"]
    picks = []
    for cls in ["loudspeaker_voice", "distant_voice", "single_bg_speaker", "babble", "demand_ambient", "esc50_events"]:
        cands = [i for i, m in enumerate(meta) if m["class"] == cls and m["snr_db"] <= 8.0]
        if cands:
            picks.append((cls, cands[0]))
    for cls, idx in picks:
        m = meta[idx]
        sp, nz, mix, den = sub["speech"][idx], sub["noise"][idx], sub["noisy"][idx], sub["input"][idx]
        pdir = DEMO_DIR / subdir / denoiser / f"{cls}_{m.get('category','')}_snr{m['snr_db']:.1f}_idx{idx}"
        pdir.mkdir(parents=True, exist_ok=True)
        pk = max(float(np.max(np.abs(mix))), float(np.max(np.abs(sp))), float(np.max(np.abs(nz))), 1e-6)
        cscale = 0.85 / pk
        save_honest_wav(pdir / "01_speech_fg_clean.wav", sp, cscale)
        save_honest_wav(pdir / "02_noise_or_bg_true.wav", nz, cscale)
        save_honest_wav(pdir / "03_noisy_mix.wav", mix, cscale)
        save_honest_wav(pdir / "04_denoised_in.wav", den, cscale)
        lines = [
            f"Phase 11 Real Demo ({subdir}/{denoiser}): {cls} ({m.get('category','')}) | SNR={m['snr_db']:+.1f} dB | fg_rev={m.get('fg_reverb')} | src={m.get('source')}",
            "ALL primary WAVs share ONE honest common gain scale. (*_cap12dB capped max +12 dB.)",
            f"{'Model':18s} | {'N%':>5s} | {'S_fg%':>5s} | {'Garb%':>5s} | {'SDR':>6s}",
            "-" * 52,
        ]
        for k, (tag, arr) in enumerate(pmap.items(), start=5):
            w = arr[idx]
            save_honest_wav(pdir / f"{k:02d}_{tag}.wav", w, cscale)
            save_honest_wav(pdir / f"{k:02d}_{tag}_cap12dB.wav", w, cscale, max_boost_db=12.0)
            en, es, eg, sdr = decomp_np(w, sp, nz)
            lines.append(f"{tag:18s} | {en:5.1f} | {es:5.1f} | {eg:5.1f} | {sdr:+5.1f}")
        (pdir / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_eval_pit_real(
    denoiser: str,
    epochs: int = 16,
    base_ch: int = 16,
    n_dp_blocks: int = 3,
    batch_size: int = 16,
    lr: float = 1.8e-3,
) -> tuple[BGVoicePITSeparator, pd.DataFrame]:
    tr = _subset(load_v4("train", denoiser), BG_SET)
    va = _subset(load_v4("val", denoiser), BG_SET)
    te = _subset(load_v4("test", denoiser), BG_SET)

    tr_is_pit = torch.tensor([m["class"] == "single_bg_speaker" for m in tr["meta"]], dtype=torch.bool)
    tr_is_cl = torch.tensor([m["class"] == "clean" for m in tr["meta"]], dtype=torch.bool)

    torch.manual_seed(42)
    np.random.seed(42)
    model = BGVoicePITSeparator(base_ch=base_ch, dropout=0.05, n_dp_blocks=n_dp_blocks, add_scale_v2=0.05)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n=== [Exp11B Real PIT] {denoiser} | params={n_par/1e3:.1f}k | train={len(tr['input'])} val={len(va['input'])} te={len(te['input'])} ===", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    dl = DataLoader(
        TensorDataset(
            torch.from_numpy(tr["input"]),
            torch.from_numpy(tr["speech"]),
            torch.from_numpy(tr["noise"]),
            tr_is_pit,
            tr_is_cl,
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    best_sc, best_st, best_ep = -1e9, None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        l_sum, n_tr = 0.0, 0
        for x, s, n, ip, ic in dl:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss, st = hybrid_pit_loss(out, s, n, ip, ic)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            l_sum += st["loss"] * len(x)
            n_tr += len(x)
        sched.step()

        w1, w2 = predict_stems(model, va["input"], batch_size=24)
        _, _, ora = pick_bg_predictions(w1, w2, va["speech"], va["noise"], va["meta"])
        asym_n, asym_s, asym_sdr, pit_n, pit_sdr, cl_rms, nz_rms = [], [], [], [], [], [], []
        for i, m in enumerate(va["meta"]):
            if m["class"] == "clean":
                cl_rms.append(float(20 * np.log10(np.sqrt(np.mean(w2[i] ** 2)) + 1e-8)))
                continue
            nz_rms.append(float(20 * np.log10(np.sqrt(np.mean(ora[i] ** 2)) + 1e-8)))
            if m["class"] == "single_bg_speaker":
                en, _, _, sdr = decomp_np(ora[i], va["speech"][i], va["noise"][i])
                pit_n.append(en); pit_sdr.append(sdr)
            else:
                en, es, _, sdr = decomp_np(w2[i], va["speech"][i], va["noise"][i])
                asym_n.append(en); asym_s.append(es); asym_sdr.append(sdr)
        cg = float(np.mean(nz_rms) - np.mean(cl_rms)) if cl_rms else 20.0
        a_n, a_s, a_sdr = float(np.mean(asym_n)), float(np.mean(asym_s)), float(np.mean(asym_sdr))
        p_n, p_sdr = float(np.mean(pit_n)), float(np.mean(pit_sdr))
        sc = 0.5 * (a_sdr + 0.08 * a_n - 0.12 * a_s) + 0.5 * (p_sdr + 0.08 * p_n) - max(0.0, 6.0 - cg) * 0.10
        is_best = sc > best_sc
        if is_best:
            best_sc, best_ep = sc, ep
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 2 == 0 or ep == epochs or is_best:
            print(
                f"  {'*' if is_best else ' '} ep {ep:2d}/{epochs}: loss={l_sum/n_tr:.2f} | "
                f"asym: N={a_n:4.1f}% S={a_s:4.1f}% SDR={a_sdr:+.2f} | pit_ora: N={p_n:4.1f}% SDR={p_sdr:+.2f} | "
                f"cgap={cg:+.1f}dB | sc={sc:+.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if best_st is not None:
        model.load_state_dict(best_st)
    ck_out = CKPT_DIR / f"exp11b_real_pit_{denoiser}.pt"
    torch.save({"state_dict": model.state_dict(), "base_ch": base_ch, "n_dp_blocks": n_dp_blocks, "denoiser": denoiser}, ck_out)

    # Evaluate on held-out real test (old exp9b vs new exp11b vs oracle_sub vs denoised_in!)
    w1, w2 = predict_stems(model, te["input"], batch_size=24)
    v2_new, _, ora_new = pick_bg_predictions(w1, w2, te["speech"], te["noise"], te["meta"])
    ora_sub = np.stack([oracle_sub_np(te["input"][i], te["speech"][i]) for i in range(len(te["input"]))], axis=0)
    pmap = {
        "denoised_in": te["input"],
        "oracle_sub": ora_sub,
        "e11_real_pit_v2": v2_new,
        "e11_real_pit_ora": ora_new,
    }
    old_ck = CKPT_DIR / f"exp9b_pit_bg_voice_{denoiser}.pt"
    if denoiser == "df3_lim20":
        old_ck = CKPT_DIR / "exp9b_pit_bg_voice_deepfilternet.pt"
    if old_ck.exists():
        om = load_pit_ckpt(old_ck)
        ow1, ow2 = predict_stems(om, te["input"], batch_size=24)
        ov2, _, _ = pick_bg_predictions(ow1, ow2, te["speech"], te["noise"], te["meta"])
        pmap["e9b_syn_pit_v2"] = ov2

    dfs = []
    for tag, parr in pmap.items():
        dt = evaluate_predictions_df(parr, te["speech"], te["noise"], te["meta"], denoiser, tag, compute_stoi=True)
        dt["clean_gap_db"] = clean_gap_from_df(dt)
        dfs.append(dt)
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(METRICS_DIR / f"exp11b_real_pit_{denoiser}_rows.csv", index=False)
    print(f"\n--- {denoiser} | bench_v4_real/test (Real RIR + tc100 + fg_reverb) ---")
    print(summarize_metrics_df(df_all, ["model", "bucket"]).to_string(), flush=True)
    _export_real_demos(denoiser, te, pmap, subdir="real_pit")
    return model, df_all


def train_and_eval_nonvoice_real(denoiser: str, epochs: int = 14, base_ch: int = 16) -> pd.DataFrame:
    tr = _subset(load_v4("train", denoiser), NV_SET)
    va = _subset(load_v4("val", denoiser), NV_SET)
    te = _subset(load_v4("test", denoiser), NV_SET)

    torch.manual_seed(42)
    np.random.seed(42)
    arch = "single_gru"
    model = build_model(arch, base_ch=base_ch)
    print(f"\n=== [Exp11C Real Non-Voice] {denoiser} | train={len(tr['input'])} val={len(va['input'])} te={len(te['input'])} ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(tr["input"]), torch.from_numpy(tr["speech"]), torch.from_numpy(tr["noise"])),
        batch_size=16, shuffle=True,
    )
    best_sc, best_st = -1e9, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        for xb, sb, nb in dl:
            opt.zero_grad(set_to_none=True)
            out = forward_model(model, arch, xb)
            loss, _ = compute_noise_loss(out["wav_n"], nb, sb, out["cplx_n"], out.get("log_mag_n"), w_garb_abs=0.55, w_sp_abs=2.5, w_sp_corr=3.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vp = predict_array(model, arch, va["input"])
        ens, ess, sdrs = [], [], []
        for i, m in enumerate(va["meta"]):
            if m["class"] == "clean":
                continue
            en, es, _, sdr = decomp_np(vp[i], va["speech"][i], va["noise"][i])
            ens.append(en); ess.append(es); sdrs.append(sdr)
        sc = float(np.mean(sdrs) + 0.08 * np.mean(ens) - 0.15 * np.mean(ess))
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"  ep {ep:2d}/{epochs}: N={np.mean(ens):4.1f}% S={np.mean(ess):4.1f}% SDR={np.mean(sdrs):+.2f} ({time.time()-t0:.1f}s)", flush=True)
    if best_st is not None:
        model.load_state_dict(best_st)
    save_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{denoiser}.pt", model, arch, base_ch, "non_voice", denoiser)

    pn = predict_array(model, arch, te["input"])
    ora = np.stack([oracle_sub_np(te["input"][i], te["speech"][i]) for i in range(len(te["input"]))], axis=0)
    pmap = {"denoised_in": te["input"], "oracle_sub": ora, "e11c_nonvoice": pn}
    dfs = []
    for tag, parr in pmap.items():
        dt = evaluate_predictions_df(parr, te["speech"], te["noise"], te["meta"], denoiser, tag, compute_stoi=False)
        dt["class_fine"] = [m["class"] for m in te["meta"]]
        dt["clean_gap_db"] = clean_gap_from_df(dt)
        dfs.append(dt)
    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(METRICS_DIR / f"exp11c_real_nv_{denoiser}_rows.csv", index=False)
    print(f"\n--- {denoiser} | Non-Voice Real Test (unseen DEMAND scenes!) ---")
    print(summarize_metrics_df(df_all, ["model", "class_fine"]).to_string(), flush=True)
    _export_real_demos(denoiser, te, pmap, subdir="real_nonvoice")
    return df_all


def run_asr_4s_eval(denoisers: list[str], model_id: str = "openai/whisper-base.en") -> None:
    if not (ASR_DIR / "meta.json").exists():
        print("[skip ASR4s] missing bench_v4_asr4s")
        return
    meta = json.load(open(ASR_DIR / "meta.json", "r", encoding="utf-8"))
    sp = np.load(ASR_DIR / "speech.npy")
    nz = np.load(ASR_DIR / "noise.npy")
    gold = [m["gold_text"] for m in meta]
    clss = [m["class"] for m in meta]
    all_dfs = []
    for d in denoisers:
        dp = ASR_DIR / f"denoised_{d}.npy"
        ck = CKPT_DIR / f"exp11b_real_pit_{d}.pt"
        if not dp.exists() or not ck.exists():
            continue
        den = np.load(dp)
        m = load_pit_ckpt(ck)
        w1, w2 = predict_stems(m, den, batch_size=12)
        v2, _, ora_p = pick_bg_predictions(w1, w2, sp, nz, meta)
        ora_s = np.stack([oracle_sub_np(den[i], sp[i]) for i in range(len(den))], axis=0)
        cands = {
            "bg_true_ref": [nz[i] for i in range(len(den))],
            "denoised_in": [den[i] for i in range(len(den))],
            "oracle_sub": [ora_s[i] for i in range(len(den))],
            "e11_pit_v2": [v2[i] for i in range(len(den))],
            "e11_pit_ora": [ora_p[i] for i in range(len(den))],
        }
        print(f"\n[ASR-4s gold] {d}: {len(den)} clips with {model_id} ...", flush=True)
        df = evaluate_asr_table(cands["bg_true_ref"], cands, clss, gold_texts=gold, model_id=model_id)
        df["denoiser"] = d
        all_dfs.append(df)
        print(df.groupby(["model", "class"])[["wer", "cer", "word_hit"]].mean().round(3).to_string(), flush=True)
    if all_dfs:
        cat = pd.concat(all_dfs, ignore_index=True)
        cat.to_csv(METRICS_DIR / "exp11_asr4s_gold_rows.csv", index=False)
        cat.groupby(["denoiser", "model", "class"])[["wer", "cer", "word_hit"]].mean().round(3).to_csv(METRICS_DIR / "exp11_asr4s_gold_summary.csv")
        print("[saved] exp11_asr4s_gold_summary.csv", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--denoisers", nargs="+", default=["deepfilternet", "df3_lim20", "dns64", "noisereduce_stat", "specsub_soft", "rnnoise"])
    parser.add_argument("--nv-denoisers", nargs="+", default=["deepfilternet", "df3_lim20", "dns64", "noisereduce_stat", "specsub_soft"])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--n-dp-blocks", type=int, default=2)
    parser.add_argument("--skip-nv", action="store_true")
    parser.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args()

    pit_dfs = []
    for d in args.denoisers:
        _, df_d = train_and_eval_pit_real(d, epochs=args.epochs, base_ch=args.base_ch, n_dp_blocks=args.n_dp_blocks)
        pit_dfs.append(df_d)
    if pit_dfs:
        merged = pd.concat(pit_dfs, ignore_index=True)
        merged.to_csv(METRICS_DIR / "exp11b_real_pit_all_rows.csv", index=False)
        summarize_metrics_df(merged, ["denoiser", "model", "bucket"]).to_csv(METRICS_DIR / "exp11b_real_pit_all_summary.csv")

    if not args.skip_nv:
        nv_dfs = []
        for d in args.nv_denoisers:
            nv_dfs.append(train_and_eval_nonvoice_real(d, epochs=12, base_ch=14))
        if nv_dfs:
            cat_nv = pd.concat(nv_dfs, ignore_index=True)
            cat_nv.to_csv(METRICS_DIR / "exp11c_real_nv_all_rows.csv", index=False)
            summarize_metrics_df(cat_nv, ["denoiser", "model", "class_fine"]).to_csv(METRICS_DIR / "exp11c_real_nv_all_summary.csv")

    if not args.skip_asr:
        run_asr_4s_eval(args.denoisers)


if __name__ == "__main__":
    main()
