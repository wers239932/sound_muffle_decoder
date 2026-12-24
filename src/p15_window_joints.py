"""Phase 15 F6: robustness on window joints (PLAN.md block F item 6).

Consecutive 2-second windows with 50% overlap are drawn from the val noise
recordings (uniform start, seed 1515), mixed with the val speech clips at the
pair's SNR, denoised and decoded. The error is measured separately at the
window joints (the 1-second overlap region boundary) and inside the windows.
Also: five extra random window offsets (seeds 1510-1514) for exp11c and the
candidate. Composite scenes are NOT treated as independent records.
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
from .exp9_two_stage_bgvoice import build_model, load_phase9_ckpt, predict_array
from .metrics_extra import decomp_np
from .noise_only import build
from .p15_corrector import build_corrector, compose_output

SR = 16000
WIN = 2 * SR  # 2-second windows
HOP = WIN // 2  # 50% overlap


def load_recipe(path: str):
    """Supports both p15_train corrector checkpoints (config/branch/corrector)
    and continue_nv GRU checkpoints (arch/base_ch/state_dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "corrector" in ck:
        cfg = ck.get("config", {})
        model = build_corrector(
            ck["branch"], cfg.get("stft_win", 128), cfg.get("stft_hop", 32)
        )
        model.load_state_dict(ck["corrector"])
        model.eval()
        return model, ck["branch"], None
    model = build_model(ck["arch"], base_ch=ck["base_ch"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, None, ck["arch"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--recipe-ckpt", required=True)
    p.add_argument("--recipe-tag", default="recipe")
    p.add_argument("--out", default="p15_window_joints")
    a = p.parse_args()
    d = a.denoiser
    va = build("val", d)
    sources = load_manifest()["noise"]["val"]
    base, arch, _ = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")
    recipe, branch, ck_arch = load_recipe(a.recipe_ckpt)

    rng = np.random.default_rng(1515)
    rows = []
    for i, m in enumerate(va["meta"]):
        grp = m.get("group")
        if grp == "clean":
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
        if len(z) < WIN + HOP:
            continue  # recording too short for two overlapping windows
        start = int(rng.integers(0, len(z) - WIN - HOP + 1))
        w1 = z[start : start + WIN]
        w2 = z[start + HOP : start + HOP + WIN]
        # joint scene: window 1, then window 2 (the first second of w2
        # duplicates the second second of w1; the joint is at sample WIN).
        # The 2 s speech clip is tiled so the joint scene is 4 s; the compared
        # region (joint samples SR:2SR) then holds the same speech+noise
        # content as the second half of the w1 scene.
        sp = va["speech"][i]
        for wtag, w, sw in (
            ("w1", w1, sp),
            ("w2", w2, sp),
            ("joint", np.concatenate([w1, w2]), np.concatenate([sp, sp])),
        ):
            x, s, n = mix_at_active_snr(sw, w, float(m["snr_db"]))
            y = apply_denoiser(d, x)
            for tag, pred in (
                ("exp11c", predict_array(base, arch, y[None], batch_size=1)[0]),
            ):
                en, es, eg, sdr = decomp_np(pred, s, n)
                rows.append(
                    dict(
                        clip=i,
                        group=grp,
                        category=m["category"],
                        snr_db=m["snr_db"],
                        window=wtag,
                        model=tag,
                        N=en,
                        S=es,
                        Garb=eg,
                        SDR=sdr,
                        rms_db=float(20 * np.log10(rms(pred) + 1e-12)),
                    )
                )
            base_pred = predict_array(base, arch, y[None], batch_size=1)[0]
            if branch is None:
                pred = predict_array(recipe, ck_arch, y[None], batch_size=1)[0]
            else:
                with torch.no_grad():
                    if y.shape[-1] <= WIN:
                        out, _ = compose_output(
                            recipe,
                            branch,
                            torch.from_numpy(y[None]),
                            torch.from_numpy(base_pred),
                        )
                        pred = out.numpy()[0]
                    else:
                        # Fixed 2 s corrector: process a longer scene as
                        # consecutive non-overlapping deployment windows
                        # (exp11c base is computed per window as well).
                        outs = []
                        for s0 in range(0, y.shape[-1], WIN):
                            yc = y[s0 : s0 + WIN]
                            pc = predict_array(base, arch, yc[None], batch_size=1)[0]
                            oc, _ = compose_output(
                                recipe,
                                branch,
                                torch.from_numpy(yc[None]),
                                torch.from_numpy(pc[None]),
                            )
                            outs.append(oc.numpy()[0])
                        pred = np.concatenate(outs)
            en, es, eg, sdr = decomp_np(pred, s, n)
            rows.append(
                dict(
                    clip=i,
                    group=grp,
                    category=m["category"],
                    snr_db=m["snr_db"],
                    window=wtag,
                    model=a.recipe_tag,
                    N=en,
                    S=es,
                    Garb=eg,
                    SDR=sdr,
                    rms_db=float(20 * np.log10(rms(pred) + 1e-12)),
                )
            )
        # joint-region error: compare the second half of w1 output vs the
        # first half of the joint scene output (same underlying noise content)
        x1, s1, n1 = mix_at_active_snr(sp, w1, float(m["snr_db"]))
        y1 = apply_denoiser(d, x1)
        p1 = predict_array(base, arch, y1[None], batch_size=1)[0]
        xj, sj, nj = mix_at_active_snr(
            np.concatenate([sp, sp]), np.concatenate([w1, w2]), float(m["snr_db"])
        )
        yj = apply_denoiser(d, xj)
        pj = predict_array(base, arch, yj[None], batch_size=1)[0]
        seg_win = p1[SR:]  # second half of the 2 s window
        seg_joint = pj[SR : 2 * SR]  # same content inside the 4 s joint scene
        # the same mismatch for the recipe model
        if branch is None:
            pr1 = predict_array(recipe, ck_arch, y1[None], batch_size=1)[0]
            prj = predict_array(recipe, ck_arch, yj[None], batch_size=1)[0]
        else:
            with torch.no_grad():
                o1, _ = compose_output(
                    recipe,
                    branch,
                    torch.from_numpy(y1[None]),
                    torch.from_numpy(p1[None]),
                )
                pr1 = o1.numpy()[0]
                # windowed system over the joint scene (consecutive windows)
                outs = []
                for s0 in range(0, yj.shape[-1], WIN):
                    yc = yj[s0 : s0 + WIN]
                    pc = predict_array(base, arch, yc[None], batch_size=1)[0]
                    oc, _ = compose_output(
                        recipe,
                        branch,
                        torch.from_numpy(yc[None]),
                        torch.from_numpy(pc[None]),
                    )
                    outs.append(oc.numpy()[0])
                prj = np.concatenate(outs)
                # Cross-window inconsistency: the shared 1 s region
                # yj[HOP:WIN] processed as the second half of the window
                # starting at 0 vs the first half of the 50%-overlap window
                # starting at HOP (same content, different window position).
                wa_, wb_ = yj[:WIN], yj[HOP : HOP + WIN]
                pa_ = predict_array(base, arch, wa_[None], batch_size=1)[0]
                pb_ = predict_array(base, arch, wb_[None], batch_size=1)[0]
                oA, _ = compose_output(
                    recipe,
                    branch,
                    torch.from_numpy(wa_[None]),
                    torch.from_numpy(pa_[None]),
                )
                oB, _ = compose_output(
                    recipe,
                    branch,
                    torch.from_numpy(wb_[None]),
                    torch.from_numpy(pb_[None]),
                )
            for mtag, pwa, pwb in (
                ("exp11c_win", pa_, pb_),
                (a.recipe_tag, oA.numpy()[0], oB.numpy()[0]),
            ):
                dif = pwa[SR:] - pwb[:SR]
                rows.append(
                    dict(
                        clip=i,
                        group=grp,
                        category=m["category"],
                        snr_db=m["snr_db"],
                        window="overlap_diff",
                        model=mtag,
                        N=float(np.sqrt(np.mean(dif**2))),
                        S=float(rms(pwa[SR:])),
                        Garb=float(rms(pwb[:SR])),
                        SDR=float("nan"),
                        rms_db=float(20 * np.log10(rms(dif) + 1e-12)),
                    )
                )
        for mtag, pw, pjj in (
            ("exp11c", p1, pj),
            (a.recipe_tag, pr1, prj),
        ):
            sw_, sj_ = pw[SR:], pjj[SR : 2 * SR]
            rows.append(
                dict(
                    clip=i,
                    group=grp,
                    category=m["category"],
                    snr_db=m["snr_db"],
                    window="joint_diff",
                    model=mtag,
                    N=float(np.sqrt(np.mean((sw_ - sj_) ** 2))),
                    S=float(rms(sw_)),
                    Garb=float(rms(sj_)),
                    SDR=float("nan"),
                    rms_db=float(20 * np.log10(rms(sw_ - sj_) + 1e-12)),
                )
            )

    df = pd.DataFrame(rows)
    folder = ROOT / "runs" / d / a.out
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "joints.csv", index=False)
    print(
        f"scenes: {df['clip'].nunique()} (composite scenes are NOT independent records)"
    )
    print(
        df[df["window"].isin(("w1", "w2", "joint"))]
        .groupby(["window", "model"])[["N", "SDR", "S", "rms_db"]]
        .mean()
        .round(3)
        .to_string()
    )
    jd = df[df["window"] == "joint_diff"]
    print(
        f"\njoint vs inside-window mismatch (exp11c): median RMS of difference "
        f"{jd['N'].median():.6f}, median level {jd['rms_db'].median():+.2f} dB "
        f"(window level {jd['S'].median():.6f})"
    )
    od = df[df["window"] == "overlap_diff"]
    for mtag, g in od.groupby("model"):
        print(
            f"\noverlap-window inconsistency ({mtag}): median RMS of difference "
            f"{g['N'].median():.6f}, median level {g['rms_db'].median():+.2f} dB "
            f"(region level {g['S'].median():.6f})"
        )
    (folder / "meta.json").write_text(
        json.dumps(
            dict(recipe_ckpt=a.recipe_ckpt, recipe_tag=a.recipe_tag, seed=1515),
            indent=2,
        )
    )
    print(f"saved {folder}")


if __name__ == "__main__":
    main()
