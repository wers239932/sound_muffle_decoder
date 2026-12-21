"""Local Whisper ASR intelligibility evaluator (WER/CER) via Hugging Face transformers.

Measures whether words in recovered background voices (`loudspeaker_voice`,
`distant_voice`, `single_bg_speaker`) are actually intelligible — NOT just high N%/env_r.
Uses `openai/whisper-base.en` locally on CPU (~290 MB download, cached by HF).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .audio_utils import SR

_WHISPER_CACHE: dict[str, tuple] = {}


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _edit_distance(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def wer(ref: str, hyp: str) -> float:
    rw = normalize_text(ref).split()
    hw = normalize_text(hyp).split()
    if not rw:
        return float("nan")
    return float(_edit_distance(rw, hw) / len(rw))


def cer(ref: str, hyp: str) -> float:
    rc = list(normalize_text(ref))
    hc = list(normalize_text(hyp))
    if not rc:
        return float("nan")
    return float(_edit_distance(rc, hc) / len(rc))


def load_whisper(model_id: str = "openai/whisper-base.en"):
    if model_id in _WHISPER_CACHE:
        return _WHISPER_CACHE[model_id]
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()
    _WHISPER_CACHE[model_id] = (proc, model)
    return proc, model


@torch.no_grad()
def transcribe_batch(wavs: list[np.ndarray], model_id: str = "openai/whisper-base.en", batch_size: int = 8) -> list[str]:
    proc, model = load_whisper(model_id)
    texts = []
    # Normalize each clip gently to peak 0.8 ONLY for ASR front-end (Whisper expects speech-level input!)
    prepped = []
    for w in wavs:
        x = np.asarray(w, dtype=np.float32)
        pk = float(np.max(np.abs(x)))
        if pk > 1e-5:
            x = x * (0.8 / pk)
        else:
            x = np.zeros(max(len(x), SR // 2), dtype=np.float32)
        prepped.append(x)
    for s in range(0, len(prepped), batch_size):
        chunk = prepped[s : s + batch_size]
        inputs = proc(chunk, sampling_rate=SR, return_tensors="pt")
        feats = inputs["input_features"]
        gen_ids = model.generate(feats, max_new_tokens=48)
        decoded = proc.batch_decode(gen_ids, skip_special_tokens=True)
        texts.extend([d.strip() for d in decoded])
    return texts


def evaluate_asr_table(
    ref_wavs: list[np.ndarray],
    candidates: dict[str, list[np.ndarray]],
    classes: list[str],
    gold_texts: list[str] | None = None,
    model_id: str = "openai/whisper-base.en",
    batch_size: int = 8,
) -> pd.DataFrame:
    """Compute WER & CER for each candidate signal vs true bg-voice transcript (or gold text)."""
    if gold_texts is None:
        refs = transcribe_batch(ref_wavs, model_id=model_id, batch_size=batch_size)
    else:
        refs = gold_texts

    rows = []
    for tag, wlist in candidates.items():
        hyps = transcribe_batch(wlist, model_id=model_id, batch_size=batch_size)
        for i, (r_txt, h_txt, cls) in enumerate(zip(refs, hyps, classes)):
            # Skip clips where reference has < 2 intelligible words (avoid div-by-1 noise!)
            if len(normalize_text(r_txt).split()) < 2:
                continue
            rows.append({
                "model": tag,
                "class": cls,
                "idx": i,
                "wer": min(wer(r_txt, h_txt), 2.0),  # cap extreme hallucination blowups at 200%
                "cer": min(cer(r_txt, h_txt), 2.0),
                "word_hit": float(len(set(normalize_text(r_txt).split()) & set(normalize_text(h_txt).split())) / max(len(set(normalize_text(r_txt).split())), 1)),
                "ref_text": normalize_text(r_txt),
                "hyp_text": normalize_text(h_txt),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="openai/whisper-base.en")
    parser.add_argument("--max-per-class", type=int, default=12)
    args = parser.parse_args()
    # Smoke-evaluate existing exp9b predictions on bench_v2_test!
    from .exp8_bg_voice import load_v2
    from .exp9_two_stage_bgvoice import filter_subset
    from .metrics_extra import oracle_sub_np

    ROOT = Path(__file__).resolve().parents[1]
    all_dfs = []
    for d in ["noisereduce_stat", "specsub_soft", "deepfilternet", "dns64"]:
        p_v2 = ROOT / "results" / "preds" / f"exp9b_pit_v2_{d}_v2test.npy"
        p_or = ROOT / "results" / "preds" / f"exp9b_pit_oracle_{d}_v2test.npy"
        if not p_v2.exists():
            continue
        sub = filter_subset(load_v2("test", d), "bg_voice")
        pv2 = np.load(p_v2)
        por = np.load(p_or)
        picks = []
        for cls in ["loudspeaker_voice", "distant_voice", "single_bg_speaker"]:
            cands = [i for i, m in enumerate(sub["meta"]) if m["class"] == cls and m["snr_db"] <= 8.0]
            picks.extend(cands[: args.max_per_class])
        refs = [sub["noise"][i] for i in picks]
        clss = [sub["meta"][i]["class"] for i in picks]
        cands_wav = {
            "denoised_in": [sub["input"][i] for i in picks],
            "oracle_sub": [oracle_sub_np(sub["input"][i], sub["speech"][i]) for i in picks],
            "pit_v2": [pv2[i] for i in picks],
            "pit_oracle_perm": [por[i] for i in picks],
        }
        print(f"\n[ASR] {d}: transcribing {len(picks)} bg_voice clips with {args.model_id} ...", flush=True)
        df = evaluate_asr_table(refs, cands_wav, clss, model_id=args.model_id)
        df["denoiser"] = d
        all_dfs.append(df)
        print(df.groupby(["model", "class"])[["wer", "cer", "word_hit"]].mean().round(3).to_string(), flush=True)
    if all_dfs:
        out = pd.concat(all_dfs, ignore_index=True)
        out_p = ROOT / "results" / "metrics" / "exp11_asr_v2test_rows.csv"
        out.to_csv(out_p, index=False)
        summ = out.groupby(["denoiser", "model", "class"])[["wer", "cer", "word_hit"]].mean().round(3)
        summ.to_csv(ROOT / "results" / "metrics" / "exp11_asr_v2test_summary.csv")
        print(f"\n[saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
