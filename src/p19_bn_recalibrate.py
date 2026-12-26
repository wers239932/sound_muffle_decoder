"""R2 e21 BN-only recalibration on the original mixed epoch-22 order."""
import hashlib
import json
import shutil

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .exp9_two_stage_bgvoice import build_model, forward_model
from .laptop_eval import evaluate, decision_row, clean_levels, _atomic_csv
from .laptop_train import _load_data
from .p17_aggregate import epoch_means
from .p18_panel_guard import validate_panel
from .p19_clean_analysis import ROOT, METRICS_DIR, SEED_RUNS
from .p19_train import verify_study_data


@torch.no_grad()
def recalibrate(model, x, rng, signature):
    model.eval()
    original = {k: t.clone() for k, t in model.state_dict().items()}
    allowed = set()
    layers = []
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm) and layer.track_running_stats:
            layers.append(layer)
            allowed.update(name + "." + k for k in ("running_mean", "running_var", "num_batches_tracked"))
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
    if not layers or len(x) != 720:
        raise ValueError("Expected BatchNorm and 720 training clips")
    order = hashlib.sha256()
    for ids in DataLoader(torch.arange(len(x)), batch_size=16, shuffle=True,
                          generator=torch.Generator().set_state(rng)):
        order.update(ids.numpy().astype("<i8").tobytes())
        forward_model(model, "single_gru", x[ids])
    model.eval()
    if order.hexdigest() != signature or any(int(b.num_batches_tracked) != 45 for b in layers):
        raise ValueError("Epoch 22 replay mismatch")
    for key, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all() or (key not in allowed and not torch.equal(tensor, original[key])):
            raise ValueError(key)
    return len(layers)


def main():
    torch.set_num_threads(6)
    dest = ROOT / "runs/p19_bn_e21"
    (dest / "data").mkdir(parents=True, exist_ok=True)
    expected = json.loads((METRICS_DIR / "laptop_s45_data.json").read_text())
    rows = []
    for seed, root in SEED_RUNS.items():
        verify_study_data(root, expected)
        panel_path = root / "data/panel.csv"
        shutil.copyfile(panel_path, dest / "data/panel.csv")
        panel = pd.read_csv(panel_path, float_precision="round_trip")
        base = pd.read_csv(root / "baseline.csv", float_precision="round_trip")
        validate_panel(panel, base)
        val = _load_data(root, "val")
        train = torch.from_numpy(_load_data(root, "train")["input"])
        folder = root / f"R2_s{seed}"
        ck = torch.load(folder / "epoch_021.pt", map_location="cpu", weights_only=True)
        model = build_model("single_gru", base_ch=14)
        model.load_state_dict(ck["model"])
        signature = json.loads((folder / "epoch_022.json").read_text())["batch_signature"]
        for variant in ("original", "recalibrated"):
            if variant == "recalibrated":
                count = recalibrate(model, train, ck["loader_rng"], signature)
                print(seed, count, "BN layers", flush=True)
            frame = evaluate(model.eval(), "single_gru", val, dest / f"s{seed}/{variant}.csv")
            row = decision_row(panel, epoch_means(base), clean_levels(base), frame, "R2", seed, 21)
            rows.append(dict(variant=variant, **row))
            _atomic_csv(pd.DataFrame(rows), dest / "summary.csv")
            print(seed, variant, row["clean_rms"], row["guarded_success"], flush=True)


if __name__ == "__main__":
    main()
