"""CPU warm start for the phase 11C environmental model. Never reads test."""
import argparse
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .exp11b_real_pit_and_asr import CKPT_DIR, ROOT, NV_SET, _subset
from .exp9_two_stage_bgvoice import load_phase9_ckpt, forward_model, predict_array
from .prepare_bench_v4_real import load_v4
from .metrics_extra import evaluate_predictions_df, summarize_metrics_df, clean_gap_from_df
from .losses import compute_noise_loss


def step(model, arch, opt, x, s, n, leak):
    model.train()
    opt.zero_grad(set_to_none=True)
    out = forward_model(model, arch, x)
    loss, _ = compute_noise_loss(out["wav_n"], n, s, out["cplx_n"], out.get("log_mag_n"),
                                 w_garb_abs=0.55, w_sp_abs=leak, w_sp_corr=3.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
    opt.step()
    return loss.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--denoiser", default="specsub_soft")
    p.add_argument("--run", default="baseline")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--leak", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    d = a.denoiser
    model, arch, ck = load_phase9_ckpt(CKPT_DIR / f"exp11c_real_nonvoice_{d}.pt")
    assert ck["denoiser"] == d
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if a.smoke:
        s, n = torch.randn(2, 2, 32000) * 0.03
        loss = step(model, arch, opt, s+n, s, n, a.leak)
        assert np.isfinite(loss)
        print("CPU smoke OK", d, loss)
        return
    folder = ROOT / "runs" / d / a.run
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(json.dumps(vars(a), indent=2))
    va = _subset(load_v4("val", d), NV_SET)

    def report(epoch):
        model.eval()
        pred = predict_array(model, arch, va["input"], batch_size=a.batch)
        assert np.isfinite(pred).all()
        df = evaluate_predictions_df(pred, va["speech"], va["noise"], va["meta"],
                                     d, str(epoch), compute_stoi=False)
        df["kind"] = [m["class"] for m in va["meta"]]
        df["clean_gap_db"] = clean_gap_from_df(df)
        df.to_csv(folder / f"val_{epoch}.csv", index=False)
        summary = summarize_metrics_df(df, ["kind"])
        print(epoch, "clean gap", clean_gap_from_df(df), summary.to_string(), flush=True)

    report(0)
    if a.epochs:
        tr = _subset(load_v4("train", d), NV_SET)
        ds = TensorDataset(*(torch.from_numpy(tr[k]) for k in ("input", "speech", "noise")))
        dl = DataLoader(ds, batch_size=a.batch, shuffle=True)
        for epoch in range(1, a.epochs+1):
            for batch in dl:
                step(model, arch, opt, *batch, a.leak)
            torch.save(dict(ck, state_dict=model.state_dict(), optimizer=opt.state_dict(),
                            epoch=epoch, rng=torch.get_rng_state()), folder / f"epoch_{epoch}.pt")
            report(epoch)


if __name__ == "__main__":
    main()
