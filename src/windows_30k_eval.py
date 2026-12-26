"""Score the Windows 30k arm on the same CPU panels as the B17 milestones."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from .b17_clean import clean_guard

from .b17_train import ARCH, schedule, fingerprint
from .b17_windows_expand import HOME
from .b17_voice import (HOME as ORIGINAL, WEIGHTS, WEIGHT_HASH, digest, panel,
                        build_model, load_phase9_ckpt, _atomic_csv, decisions, extended)
from .windows_b17_eval import audit, _load_data


def main():
    torch.set_num_threads(3)
    root = ORIGINAL/"cpu_probe"
    if digest(WEIGHTS) != WEIGHT_HASH:
        raise ValueError("exp11c mismatch")
    with np.load(root/"data/val_quiet.npz") as q, np.load(root/"data/events.npz") as e:
        data = _load_data(root, "val"), dict(q), dict(e)
    voices = panel()
    with (HOME/"extra.jsonl").open(encoding="utf8") as f:
        hashes = {json.loads(line)["input_hash"] for line in f}
    if len(hashes) != 20000 or hashes.intersection(voices[-1]):
        raise ValueError("duplicate expanded input")
    dest = HOME/"evaluation"
    audit(load_phase9_ckpt(WEIGHTS)[0], dest/"exp11c", data, voices, WEIGHT_HASH)

    def scores(folder):
        return (json.loads((folder/"summary.json").read_text())["metrics"],
                pd.read_csv(folder/"voice_groups.csv", index_col="group"))

    base, ref = scores(dest/"exp11c")
    marker = json.loads((HOME/"complete.json").read_text())
    identity = hashlib.sha256(json.dumps(marker, sort_keys=True).encode()).hexdigest()
    ids = schedule(30000, 45, 1250)
    results = []
    for step in (625, 1250):
        path = HOME/"training"/f"step-{step:04d}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        torch.manual_seed(45)
        model = build_model(ARCH, base_ch=14)
        expected = dict(width=14, size=30000, seed=45, total=1250, data=identity,
                        init=fingerprint(model), order=hashlib.sha256(ids.tobytes()).hexdigest())
        if any(ck["config"][k] != v for k,v in expected.items()) or ck["step"] != step:
            raise ValueError("wrong checkpoint")
        if len(ck["history"]) != step or any(h["step"] != i+1 or
                h["batch"] != hashlib.sha256(ids[i].tobytes()).hexdigest()
                for i,h in enumerate(ck["history"])):
            raise ValueError("wrong training history")
        model.load_state_dict(ck["model"])
        folder = dest/str(step)
        audit(model, folder, data, voices, digest(path))
        metrics, groups = scores(folder)
        delta = (groups-ref).loc[["v4_loudspeaker_voice", "fresh_loudspeaker_voice"]]
        ok = bool(((delta.sdr >= -.1) & (delta.S <= 1) & (delta.gain_error <= .01)).all())
        hist = decisions(base, metrics)
        ext = extended(base, metrics, hist)
        clean, worst = clean_guard(pd.read_csv(dest/"exp11c/voice.csv"),
                                   pd.read_csv(folder/"voice.csv"))
        _atomic_csv(worst, folder/"v4_clean.csv")
        results.append(dict(step=step, **hist, **ext, voice_pass=ok, **clean,
                            quality_pass=ok and clean["v4_clean_pass"] and ext["panel_pass"]))
        _atomic_csv(pd.DataFrame(results), dest/"quality.csv")


if __name__ == "__main__":
    main()
