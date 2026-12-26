"""Independent local voice-scene check for checkpoints from either B17 worker."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .b17_clean import clean_guard

from .audio_utils import mix_at_active_snr
from .b15_prepare import WEIGHTS, WEIGHT_HASH, digest
from .b17_colab import HOME, ARMS, ARCH, build_model, check, decisions
from .b17_guard import extended
from .bg_voice_fx import apply_loudspeaker_voice
from .dataset import load_manifest, read_audio_16k
from .denoisers import apply_denoiser
from .exp9_two_stage_bgvoice import load_phase9_ckpt, predict_array
from .laptop_eval import _atomic_csv
from .metrics_extra import decomp_np, clean_window_stats
from .prepare_bench_v4_real import OUT_DIR


def panel():
    root = OUT_DIR/"val"
    meta = json.loads((root/"meta.json").read_text())
    x, s, n = [np.load(root/(k+".npy")) for k in ("denoised_specsub_soft","speech","noise")]
    if not all(a.shape == (280, 32000) and np.isfinite(a).all() for a in (x,s,n)):
        raise ValueError("invalid v4 validation cache")
    groups = ["v4_"+m["class"] for m in meta]
    if len(set(groups)) != 7 or any(groups.count(k) != 40 for k in groups):
        raise ValueError("invalid class counts")
    ids = [f"v4/val/{i}" for i in range(len(meta))]
    manifest = load_manifest()
    train = {m["speaker"] for m in manifest["speech"]["train"]}
    train.update(json.loads(line)["speaker"] for line in (HOME/"manifest.jsonl").read_text().splitlines())
    pools = {}
    for m in manifest["speech"]["val"]:
        pools.setdefault(m["speaker"], []).append(Path(m["path"]))
    speakers = sorted(pools)
    if len(speakers) != 8 or set(speakers) & train:
        raise ValueError("invalid speaker split")
    rng = np.random.default_rng(17191)
    for paths in pools.values():
        paths.sort()
        rng.shuffle(paths)
    extra = []
    for j in range(40):
        a, b = speakers[j%8], speakers[(j+1+j//8)%8]
        pa, pb = pools[a].pop(), pools[b].pop()
        def crop(path):
            wave = read_audio_16k(str(path))
            if len(wave) < 32000:
                wave = np.tile(wave, int(np.ceil(32000/len(wave))))
            offset = int(rng.integers(len(wave)-32000+1))
            return wave[offset:offset+32000], offset
        fg, ia = crop(pa)
        bg, ib = crop(pb)
        voice = apply_loudspeaker_voice(bg, rng, 16000, out_len=32000)
        snr = (0,3,6,10,14)[j//8]
        y, speech, target = mix_at_active_snr(fg, voice, snr_db=snr, target_active_rms=.1)
        if min(np.linalg.norm(speech), np.linalg.norm(target)) < .01:
            raise ValueError("silent voice")
        extra.append((apply_denoiser("specsub_soft", y), speech, target))
        ids.append(f"fresh/{pa.stem}/{ia}/{pb.stem}/{ib}/{snr}")
        groups.append("fresh_loudspeaker_voice")
    inputs, speech, noise = [np.concatenate((v, np.stack(e))) for v,e in zip((x,s,n),zip(*extra))]
    hashes = [hashlib.sha256(v).hexdigest() for v in inputs]
    if len(set(hashes)) != 320 or set(hashes) & {
            json.loads(line)["input_hash"] for line in (HOME/"manifest.jsonl").read_text().splitlines()}:
        raise ValueError("duplicate input")
    return inputs, speech, noise, ids, groups, hashes


def measure(model, data):
    x, s, n, ids, groups, hashes = data
    pred = predict_array(model.eval(), ARCH, x, batch_size=8)
    rows = []
    for i, y in enumerate(pred):
        row = dict(scene=ids[i], group=groups[i], input_sha256=hashes[i])
        if groups[i] == "v4_clean":
            row.update(rms=float(20*np.log10(np.sqrt(np.mean(y*y))+1e-8)), **clean_window_stats(y))
        else:
            diag = {}
            N,S,G,sdr = decomp_np(y,s[i],n[i],diagnostics=diag)
            row.update(N=N,S=S,G=G,sdr=sdr,gain=diag["coef_n"],gain_error=abs(diag["coef_n"]-1))
        if not all(np.isfinite(v) for v in row.values() if not isinstance(v,str)):
            raise ValueError(ids[i])
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = df.groupby("group").mean(numeric_only=True)
    summary.loc["v4_clean","clean_max_20ms_db"] = df.clean_max_20ms_db.max()
    return df, summary


def main(seed):
    torch.set_num_threads(6)
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("bad exp11c")
    data = panel()
    dest = HOME/"voice_audit"/f"s{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    reference, ref = measure(load_phase9_ckpt(WEIGHTS)[0], data)
    _atomic_csv(reference, dest/"baseline.csv")
    _atomic_csv(ref.reset_index(), dest/"baseline_groups.csv")
    print(ref.to_string(), flush=True)
    results = []
    for arm,(width,_) in ARMS.items():
        for step in (625,1250):
            path = HOME/"full"/f"s{seed}"/arm/f"step-{step:06}.zip"
            if not path.exists():
                continue
            ck = check(path, path.with_suffix(".sha256").read_text().strip(),
                       (HOME/"bundle.sha256").read_text().strip(), arm, seed, 1250, step)
            m = build_model(ARCH, base_ch=width)
            m.load_state_dict(ck["model"])
            clips, scores = measure(m, data)
            _atomic_csv(clips, dest/f"{arm}_{step}.csv")
            clean, worst = clean_guard(reference, clips)
            _atomic_csv(worst, dest/f"{arm}_{step}_v4_clean.csv")
            delta = scores-ref
            _atomic_csv(scores.join(delta.add_prefix("delta_")).reset_index(), dest/f"{arm}_{step}_groups.csv")
            voice = delta.loc[["v4_loudspeaker_voice","fresh_loudspeaker_voice"]]
            passed = bool(((voice.sdr >= -.1) & (voice.S <= 1) & (voice.gain_error <= .01)).all())
            b, c = ck["metrics"]["baseline"], ck["metrics"][str(step)]
            hist = decisions(b,c)
            ext = extended(b,c,hist)
            results.append(dict(arm=arm,step=step,**hist,**ext,voice_pass=passed,
                                **clean, quality_pass=passed and clean["v4_clean_pass"] and ext["panel_pass"]))
    _atomic_csv(pd.DataFrame(results,columns=None if results else ["arm","step","quality_pass"]),dest/"quality.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=45)
    main(**vars(p.parse_args()))
