"""Phase 10: Clean-speech gate, codec-robust Router & Classifiers, and DF3 atten_lim robustness.

Closes the concrete real-world gaps measured in Phase 3B & Phase 4:
  1. `clean vs noisy` binary gate (`mag_only` CNN) -> suppresses hiss on clean speech
     when layered on top of `exp7`/`exp9` recoverers.
  2. Codec-robust `Denoiser-ID` router trained across `float32`, `MP3 64/128k`, `Opus 16/32k`
     (evaluated on both `bench_v1` and `bench_v2_bgvoice`).
  3. Codec-robust noise-type classifier (`exp4` crashed from 41.7% -> 0.0% on DNS64 MP3 64k!).
  4. `DF3 atten_lim_db` (6..100 dB) robustness test & multi-atten fine-tuning
     (`exp4` crashed to `wav_r=0.211` even though `oracle_r=0.938` at `6 dB`!).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .audio_utils import SR
from .dataset import load_manifest, make_mixture
from .denoisers import deepfilternet_apply
from .exp3_conditions import _load_cls
from .exp3b_codec_and_neural import degrade
from .exp8_bg_voice import load_v2
from .exp9_two_stage_bgvoice import (
    build_model,
    filter_subset,
    forward_model,
    load_phase9_ckpt,
    predict_array,
    save_phase9_ckpt,
)
from .losses import compute_noise_loss
from .metrics_extra import clean_gap_from_df, evaluate_predictions_df, oracle_sub_np, summarize_metrics_df
from .models import NoiseClassifierCNN, compute_stft_features
from .train_eval import LOG_FLOOR, load_split_arrays

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "results" / "checkpoints"
METRICS_DIR = ROOT / "results" / "metrics"
LENGTH = 2 * SR

ALL_7 = ["specsub_soft", "specsub_hard", "noisereduce_stat", "wiener_dd", "rnnoise", "deepfilternet", "dns64"]
CODECS = ["float32", "mp3_128k", "mp3_64k", "opus_32k", "opus_16k"]
ATTEN_LEVELS = [6.0, 12.0, 20.0, 30.0, 60.0, 100.0]


def _train_mag_cls(
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    va_x: np.ndarray,
    va_y: np.ndarray,
    num_classes: int,
    epochs: int = 14,
    batch_size: int = 32,
    base_ch: int = 16,
    lr: float = 2e-3,
    save_path: Path | None = None,
    seed: int = 42,
) -> tuple[NoiseClassifierCNN, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NoiseClassifierCNN(in_ch=1, num_classes=num_classes, base_ch=base_ch, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    tr_dl = DataLoader(TensorDataset(torch.from_numpy(tr_x), torch.from_numpy(tr_y.astype(np.int64))), batch_size=batch_size, shuffle=True)
    va_dl = DataLoader(TensorDataset(torch.from_numpy(va_x), torch.from_numpy(va_y.astype(np.int64))), batch_size=64, shuffle=False)

    best_score = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_dl:
            feats, _ = compute_stft_features(xb, "mag_only", log_floor=LOG_FLOOR)
            # Mild random gain augmentation (+-6 dB) for robustness
            g = torch.empty((len(xb), 1, 1, 1)).uniform_(-0.7, 0.7)
            feats = feats + g / 3.0
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(feats), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                feats, _ = compute_stft_features(xb, "mag_only", log_floor=LOG_FLOOR)
                pr = F.softmax(model(feats), dim=-1).cpu().numpy()
                ps.append(pr)
                ys.append(yb.numpy())
        p_all = np.concatenate(ps, axis=0)
        y_all = np.concatenate(ys, axis=0)
        if num_classes == 2:
            sc = float(roc_auc_score(y_all, p_all[:, 1]))
        else:
            sc = float(f1_score(y_all, p_all.argmax(axis=1), average="macro"))
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "input_mode": "mag_only", "num_classes": num_classes, "base_ch": base_ch}, save_path)
    return model, best_score


@torch.no_grad()
def _eval_mag_cls(model: NoiseClassifierCNN, x: np.ndarray, y: np.ndarray, batch_size: int = 64) -> tuple[np.ndarray, float, float]:
    model.eval()
    ps = []
    for s in range(0, len(x), batch_size):
        xb = torch.from_numpy(x[s : s + batch_size])
        feats, _ = compute_stft_features(xb, "mag_only", log_floor=LOG_FLOOR)
        ps.append(F.softmax(model(feats), dim=-1).cpu().numpy())
    probs = np.concatenate(ps, axis=0)
    pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y, pred))
    mf1 = float(f1_score(y, pred, average="macro"))
    return probs, acc, mf1


def _codec_augment_batch(wavs: np.ndarray, rng: np.random.Generator, probs=(0.40, 0.15, 0.15, 0.15, 0.15)) -> np.ndarray:
    choices = rng.choice(CODECS, size=len(wavs), p=probs)
    out = np.empty_like(wavs, dtype=np.float32)

    def _one(i: int) -> tuple[int, np.ndarray]:
        c = str(choices[i])
        if c == "float32":
            return i, wavs[i].astype(np.float32)
        return i, degrade(wavs[i], c)

    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, w in ex.map(_one, range(len(wavs))):
            out[i] = w
    return out


def _apply_fixed_codec(wavs: np.ndarray, codec: str) -> np.ndarray:
    if codec == "float32":
        return wavs.astype(np.float32)
    out = np.empty_like(wavs, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i, w in ex.map(lambda i: (i, degrade(wavs[i], codec)), range(len(wavs))):
            out[i] = w
    return out


def run_clean_gates(denoisers: list[str]) -> pd.DataFrame:
    print("\n=== [Exp10A] Clean-vs-Noisy Binary Gate (mag_only CNN) ===", flush=True)
    rows = []
    for d in denoisers:
        tr = load_v2("train", d)
        va = load_v2("val", d)
        te = load_v2("test", d)
        # Rebalance clean vs noisy slightly via sampling weights (duplicate clean 4x so ~35% clean)
        tr_y = np.array([0 if m["class"] == "clean" else 1 for m in tr["meta"]], dtype=np.int64)
        va_y = np.array([0 if m["class"] == "clean" else 1 for m in va["meta"]], dtype=np.int64)
        te_y = np.array([0 if m["class"] == "clean" else 1 for m in te["meta"]], dtype=np.int64)
        cl_idx = np.where(tr_y == 0)[0]
        rep = np.repeat(cl_idx, 4)
        tr_x_bal = np.concatenate([tr["input"], tr["input"][rep]], axis=0)
        tr_y_bal = np.concatenate([tr_y, tr_y[rep]], axis=0)

        ck_p = CKPT_DIR / f"exp10_clean_gate_{d}.pt"
        gate_m, val_auc = _train_mag_cls(
            tr_x_bal, tr_y_bal, va["input"], va_y, num_classes=2, epochs=12, base_ch=16, save_path=ck_p
        )
        va_p, _, _ = _eval_mag_cls(gate_m, va["input"], va_y)
        te_p, _, _ = _eval_mag_cls(gate_m, te["input"], te_y)
        te_auc = float(roc_auc_score(te_y, te_p[:, 1]))
        # Choose soft threshold on val giving >= 95% recall on noisy clips (rarely kills real noise!)
        noisy_scores = va_p[va_y == 1, 1]
        thr = float(np.clip(np.percentile(noisy_scores, 5), 0.15, 0.85))
        pred_noisy = (te_p[:, 1] >= thr).astype(np.float32)
        tpr = float(pred_noisy[te_y == 1].mean())
        fpr = float(pred_noisy[te_y == 0].mean())

        # Measure clean_gap boost on exp9b_pit (preferred), exp9 two_stage, or exp7_clean
        base_gap, gated_gap, n_drop, gated_src = float("nan"), float("nan"), float("nan"), "none"
        pit_ck = CKPT_DIR / f"exp9b_pit_bg_voice_{d}.pt"
        cand = sorted(CKPT_DIR.glob(f"exp9_two_stage_bg_voice_{d}*.pt"))
        if pit_ck.exists() or cand:
            sub = filter_subset(te, "bg_voice")
            sub_y = np.array([0 if m["class"] == "clean" else 1 for m in sub["meta"]], dtype=np.int64)
            sp_p, _, _ = _eval_mag_cls(gate_m, sub["input"], sub_y)
            if pit_ck.exists():
                from .exp9b_pit_separator import load_pit_ckpt, predict_stems
                pm = load_pit_ckpt(pit_ck)
                _, raw_pred = predict_stems(pm, sub["input"], batch_size=24)
                gated_src = "exp9b_pit_v2"
            else:
                rm, ra, _ = load_phase9_ckpt(cand[0])
                raw_pred = predict_array(rm, ra, sub["input"])
                gated_src = cand[0].stem
            # Soft ramp around threshold: 0 below thr-0.15, 1 above thr+0.15
            g = np.clip((sp_p[:, 1] - (thr - 0.15)) / 0.30, 0.0, 1.0)[:, None].astype(np.float32)
            gated = raw_pred * g
            df_raw = evaluate_predictions_df(raw_pred, sub["speech"], sub["noise"], sub["meta"], d, "raw")
            df_gat = evaluate_predictions_df(gated, sub["speech"], sub["noise"], sub["meta"], d, "gated")
            base_gap = clean_gap_from_df(df_raw)
            gated_gap = clean_gap_from_df(df_gat)
            n_drop = float(df_raw[df_raw["bucket"] != "clean"]["N%"].mean() - df_gat[df_gat["bucket"] != "clean"]["N%"].mean())

        row = {
            "denoiser": d,
            "gated_model": gated_src,
            "val_auroc": round(val_auc, 3),
            "test_auroc": round(te_auc, 3),
            "thr": round(thr, 3),
            "noisy_tpr": round(tpr, 3),
            "clean_fpr": round(fpr, 3),
            "raw_clean_gap_db": round(base_gap, 2),
            "gated_clean_gap_db": round(gated_gap, 2),
            "N%_delta_after_gate": round(-n_drop, 2) if np.isfinite(n_drop) else np.nan,
        }
        rows.append(row)
        print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp10_clean_gates.csv", index=False)
    return df


def run_codec_robust_router() -> pd.DataFrame:
    print("\n=== [Exp10B] Codec-Robust Denoiser-ID Router (7 denoisers) ===", flush=True)
    rng = np.random.default_rng(1010)
    tr_xs, tr_ys, va_xs, va_ys = [], [], [], []
    for di, d in enumerate(ALL_7):
        tr = load_split_arrays("train", d)
        va = load_split_arrays("val", d)
        idx = rng.choice(len(tr["input"]), size=350, replace=False)
        x_sub = tr["input"][idx]
        x_aug = _codec_augment_batch(x_sub, rng)
        tr_xs.append(x_aug)
        tr_ys.append(np.full(len(x_aug), di, dtype=np.int64))
        va_xs.append(_codec_augment_batch(va["input"][:80], rng))
        va_ys.append(np.full(80, di, dtype=np.int64))
    tr_x = np.concatenate(tr_xs, axis=0)
    tr_y = np.concatenate(tr_ys, axis=0)
    va_x = np.concatenate(va_xs, axis=0)
    va_y = np.concatenate(va_ys, axis=0)

    ck_p = CKPT_DIR / "exp10_denoiser_id_robust.pt"
    rob_m, val_f1 = _train_mag_cls(tr_x, tr_y, va_x, va_y, num_classes=len(ALL_7), epochs=14, base_ch=20, save_path=ck_p)
    old_m, _ = _load_cls(CKPT_DIR / "exp4_denoiser_id_cls.pt")
    print(f"  trained {ck_p.name} (val_macro_f1={val_f1:.3f})", flush=True)

    rows = []
    te_idx = rng.choice(300, size=100, replace=False)
    for codec in CODECS:
        xs, ys = [], []
        for di, d in enumerate(ALL_7):
            te = load_split_arrays("test", d)
            xs.append(_apply_fixed_codec(te["input"][te_idx], codec))
            ys.append(np.full(len(te_idx), di, dtype=np.int64))
        tx = np.concatenate(xs, axis=0)
        ty = np.concatenate(ys, axis=0)
        _, acc_old, f1_old = _eval_mag_cls(old_m, tx, ty)
        _, acc_rob, f1_rob = _eval_mag_cls(rob_m, tx, ty)
        row = {"codec": codec, "old_acc": round(acc_old, 3), "rob_acc": round(acc_rob, 3), "old_f1": round(f1_old, 3), "rob_f1": round(f1_rob, 3)}
        rows.append(row)
        print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp10_router_codec_robust.csv", index=False)
    with open(METRICS_DIR / "exp10_denoiser_id_robust.json", "w", encoding="utf-8") as f:
        json.dump({"denoisers": ALL_7, "results": rows}, f, indent=2)
    return df


def run_codec_robust_classifiers(denoisers: list[str]) -> pd.DataFrame:
    print("\n=== [Exp10C] Codec-Robust Noise-Type Classifiers ===", flush=True)
    rng = np.random.default_rng(1020)
    rows = []
    for d in denoisers:
        tr = load_split_arrays("train", d)
        va = load_split_arrays("val", d)
        te = load_split_arrays("test", d)
        tr_y = np.array([m["class_idx"] for m in tr["meta"]], dtype=np.int64)
        va_y = np.array([m["class_idx"] for m in va["meta"]], dtype=np.int64)
        te_y = np.array([m["class_idx"] for m in te["meta"]], dtype=np.int64)
        # Double dataset: clean float32 + codec-augmented copy
        tr_x_aug = np.concatenate([tr["input"], _codec_augment_batch(tr["input"], rng, probs=(0.0, 0.25, 0.25, 0.25, 0.25))], axis=0)
        tr_y_aug = np.concatenate([tr_y, tr_y], axis=0)
        va_x_aug = _codec_augment_batch(va["input"], rng)

        ck_p = CKPT_DIR / f"exp10_cls_robust_{d}.pt"
        rob_c, _ = _train_mag_cls(tr_x_aug, tr_y_aug, va_x_aug, va_y, num_classes=10, epochs=14, base_ch=16, save_path=ck_p)
        old_c, _ = _load_cls(CKPT_DIR / f"exp4_spec_cls_{d}.pt")

        for codec in ["float32", "mp3_64k", "opus_32k", "opus_16k"]:
            tx = _apply_fixed_codec(te["input"], codec)
            _, ao, fo = _eval_mag_cls(old_c, tx, te_y)
            _, ar, fr = _eval_mag_cls(rob_c, tx, te_y)
            row = {"denoiser": d, "codec": codec, "old_acc": round(ao, 3), "rob_acc": round(ar, 3), "old_f1": round(fo, 3), "rob_f1": round(fr, 3)}
            rows.append(row)
            print(" ", row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "exp10_cls_codec_robust.csv", index=False)
    return df


def run_df3_multiatten(arch: str = "single_gru", base_ch: int = 12, epochs: int = 10) -> pd.DataFrame:
    print(f"\n=== [Exp10D] DF3 Multi-Attenuation-Limit Robustness (6..100 dB, arch={arch}) ===", flush=True)
    manifest = load_manifest()
    rng = np.random.default_rng(1040)
    # Generate compact multi-atten DF3 train/val/test sets (cache under data/cache/df3_multiatten)
    mdir = ROOT / "data" / "cache" / "df3_multiatten"
    mdir.mkdir(parents=True, exist_ok=True)

    def _gen_split(name: str, n_clips: int, levels: list[float], seed: int) -> dict:
        sp_dir = mdir / name
        sp_dir.mkdir(exist_ok=True)
        if (sp_dir / "meta.json").exists():
            return {
                "input": np.load(sp_dir / "input.npy"),
                "speech": np.load(sp_dir / "speech.npy"),
                "noise": np.load(sp_dir / "noise.npy"),
                "meta": json.load(open(sp_dir / "meta.json")),
            }
        r = np.random.default_rng(seed)
        classes = manifest["classes"]
        inp = np.zeros((n_clips, LENGTH), dtype=np.float32)
        sp = np.zeros((n_clips, LENGTH), dtype=np.float32)
        nz = np.zeros((n_clips, LENGTH), dtype=np.float32)
        metas = []
        for i in tqdm(range(n_clips), desc=f"df3_ma/{name}", leave=False):
            cls = str(classes[i % len(classes)])
            snr_db = 100.0 if cls == "clean" else float(r.choice([-5.0, 0.0, 5.0, 10.0, 15.0]) + r.uniform(-1.0, 1.0))
            att = float(levels[i % len(levels)])
            m = make_mixture(manifest, "train" if name == "train" else ("val" if name == "val" else "test"), LENGTH, snr_db, r, force_class=cls)
            inp[i] = deepfilternet_apply(m["noisy"], SR, atten_lim_db=att)
            sp[i] = m["speech"]
            nz[i] = m["noise"]
            mt = dict(m["meta"])
            mt["atten_lim_db"] = att
            mt["class_idx"] = classes.index(cls)
            metas.append(mt)
        inp = np.nan_to_num(inp, nan=0.0, posinf=0.0, neginf=0.0)
        np.save(sp_dir / "input.npy", inp)
        np.save(sp_dir / "speech.npy", sp)
        np.save(sp_dir / "noise.npy", nz)
        json.dump(metas, open(sp_dir / "meta.json", "w"))
        return {"input": inp, "speech": sp, "noise": nz, "meta": metas}

    tr = _gen_split("train", 600, ATTEN_LEVELS, 1041)
    va = _gen_split("val", 120, ATTEN_LEVELS, 1042)
    te = _gen_split("test", 180, ATTEN_LEVELS, 1043)

    # Train multi-atten recoverer
    model = build_model(arch, base_ch=base_ch)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    dl = DataLoader(TensorDataset(torch.from_numpy(tr["input"]), torch.from_numpy(tr["speech"]), torch.from_numpy(tr["noise"])), batch_size=16, shuffle=True)
    best_sc, best_st = -1e9, None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, sb, nb in dl:
            opt.zero_grad(set_to_none=True)
            out = forward_model(model, arch, xb)
            loss, _ = compute_noise_loss(out["wav_n"], nb, sb, out["cplx_n"], out.get("log_mag_n"), s_hat=out.get("wav_s"), w_stage1_s=1.0 if "wav_s" in out else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        vp = predict_array(model, arch, va["input"])
        dv = evaluate_predictions_df(vp, va["speech"], va["noise"], va["meta"], "deepfilternet", "ma")
        dn = dv[dv["bucket"] != "clean"]
        sc = float(dn["SDR"].mean() + 0.06 * dn["N%"].mean() - 0.12 * dn["S%"].mean() - 0.04 * dn["Garb%"].mean())
        if sc > best_sc:
            best_sc = sc
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    save_phase9_ckpt(CKPT_DIR / f"exp10_df3_multiatten_{arch}.pt", model, arch, base_ch, "multiatten", "deepfilternet")

    # Evaluate across atten_lim_db: multi-atten model vs oracle_sub vs denoised_in
    te_preds = predict_array(model, arch, te["input"])
    ora_preds = np.stack([oracle_sub_np(te["input"][i], te["speech"][i]) for i in range(len(te["input"]))], axis=0)
    dfs = []
    for tag, parr in [("denoised_in", te["input"]), ("oracle_sub", ora_preds), (f"multiatten_{arch}", te_preds)]:
        dt = evaluate_predictions_df(parr, te["speech"], te["noise"], te["meta"], "deepfilternet", tag)
        dt["atten_lim_db"] = [m["atten_lim_db"] for m in te["meta"]]
        dfs.append(dt)
    df_all = pd.concat(dfs, ignore_index=True)
    summ = summarize_metrics_df(df_all, ["atten_lim_db", "model"])
    summ.to_csv(METRICS_DIR / "exp10_df3_multiatten.csv")
    print(summ.to_string(), flush=True)
    return summ


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["gates", "router", "cls", "df3_atten"])
    parser.add_argument("--denoisers", nargs="+", default=["deepfilternet", "noisereduce_stat", "specsub_soft", "dns64"])
    parser.add_argument("--df3-arch", default="single_gru")
    args = parser.parse_args()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    if "gates" in args.tasks:
        run_clean_gates(args.denoisers)
    if "router" in args.tasks:
        run_codec_robust_router()
    if "cls" in args.tasks:
        run_codec_robust_classifiers(args.denoisers)
    if "df3_atten" in args.tasks:
        run_df3_multiatten(arch=args.df3_arch)


if __name__ == "__main__":
    main()
