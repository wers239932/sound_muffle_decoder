"""B17 controller. Training only starts via the explicit run command."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import time
import uuid
import zipfile

import pandas as pd
import torch

from .b17_guard import extended, finite, verify_rows
from .b15_colab import Colab, safe_balance, sha
from .b17_train import ARMS, ARCH, build_model, schedule
from .exp9_two_stage_bgvoice import save_phase9_ckpt, load_phase9_ckpt
from .p15_aggregate import feasible, success

HOME = Path(__file__).resolve().parents[1]/"runs/b17"


def check(path, checksum, digest, arm, seed, total, step, device="cuda"):
    if sha(path) != checksum:
        raise ValueError("SHA mismatch")
    with zipfile.ZipFile(path) as z:
        if z.namelist() != ["out/state.pt"]:
            raise ValueError("unexpected archive")
        ck = torch.load(io.BytesIO(z.read("out/state.pt")), weights_only=True, map_location="cpu")
    cfg = ck["config"]
    width, n = ARMS[arm]
    expected = dict(bundle=digest, arm=arm, seed=seed, total=total, width=width, size=n, device=device)
    if any(cfg[k] != v for k, v in expected.items()) or ck["step"] != step or not 0 < step <= total:
        raise ValueError("wrong checkpoint")
    if len(ck["history"]) != step or ck["scheduler"]["last_epoch"] != step:
        raise ValueError("incorrect progress")
    ids = schedule(n, seed, total)
    if hashlib.sha256(ids.tobytes()).hexdigest() != cfg["order"]:
        raise ValueError("wrong schedule")
    for i, row in enumerate(ck["history"]):
        if row["step"] != i+1 or row["batch"] != hashlib.sha256(ids[i].tobytes()).hexdigest():
            raise ValueError("wrong batch")
    model = build_model(ARCH, base_ch=width)
    model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(ck["optim"])
    if len(opt.state) != len(list(model.parameters())) or any(int(s["step"]) != step for s in opt.state.values()):
        raise ValueError("AdamW step mismatch")
    for p, s in opt.state.items():
        for k in ("exp_avg", "exp_avg_sq"):
            if s[k].shape != p.shape or not torch.isfinite(s[k]).all():
                raise ValueError("bad AdamW state")
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("bad model")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    scheduler.load_state_dict(ck["scheduler"])
    if scheduler.T_max != total or scheduler.get_last_lr() != [opt.param_groups[0]["lr"]]:
        raise ValueError("invalid scheduler")
    torch.Generator().set_state(ck["rng"])
    if device == "cuda" and not ck["gpu_rng"].numel():
        raise ValueError("missing CUDA RNG")
    finite(ck["history"])
    for row in ck["history"]:
        for field in ("loss", "lr", "grad", "clean_raw", "clean_count"):
            if type(row[field]) not in (int, float):
                raise ValueError("invalid training history")
        if (not 0 <= row["clean_count"] <= 16 or row["clean_clamped"] is not (row["clean_raw"] > 50.0)):
            raise ValueError("invalid clean statistics")
    marks = {str(m) for m in (625, total) if m <= step}
    if marks:
        marks.add("baseline")
    if set(ck["metrics"]) != marks or set(ck["clips"]) != marks:
        raise ValueError("unexpected evaluations")
    for key in marks:
        verify_rows(ck["clips"][key], ck["metrics"][key])
        decisions(ck["metrics"]["baseline"], ck["metrics"][key])
    return ck


def latest(folder, digest, arm, seed, total, device="cuda"):
    for path in sorted(folder.glob("step-*.zip"), reverse=True):
        try:
            step = int(path.stem.split("-")[1])
            checksum = path.with_suffix(".sha256").read_text().strip()
            return step, path, check(path, checksum, digest, arm, seed, total, step, device)
        except FileNotFoundError as exc:
            if exc.filename != str(path.with_suffix(".sha256")):
                raise
            print("INVALID", path, repr(exc), flush=True)
        except Exception as exc:
            print("INVALID", path, repr(exc), flush=True)
    return 0, None, None


def resume_point(folder, digest, arm, seed, total):
    previous = latest(folder, digest, arm, seed, total)
    if not previous[0] and any(folder.glob("step-*")):
        raise ValueError(f"No verified checkpoint in {folder}, inspect or recover before restart")
    return previous


def decisions(base, current):
    finite(base)
    finite(current)

    def convert(m):
        return dict(clean_gap=m["clean"]["gap"], **{
            k: dict(N=m[k]["N"], S=m[k]["S"], SDR=m[k]["sdr"])
            for k in ("ambient", "transient", "varying")})
    b, c = convert(base), convert(current)
    ok, reason = feasible(b, c)
    dual = ok and all(success(b, c, k) for k in ("transient", "varying"))
    delta = {k: current["clean"][k]-base["clean"][k]
             for k in ("rms", "clean_p95_20ms_db", "clean_max_20ms_db")}
    clean = max(delta.values()) <= 1.
    return dict(reason=reason, admissible=ok, dual_success=dual, clean_guard=clean,
                guarded_success=dual and clean, fp_budget_ok=all(
                    current[k]["fp_per_min"] <= 1 for k in ("event-12", "event-20")),
                **{"delta_"+k: v for k, v in delta.items()})


def report(folder, states):
    rows = []
    for a, b in (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D")):
        if a not in states or b not in states:
            continue
        left, right = states[a], states[b]
        if ARMS[a][0] == ARMS[b][0]:
            if left["config"]["init"] != right["config"]["init"]:
                raise ValueError("initial weights differ")
        else:
            for x, y in zip(left["history"], right["history"]):
                if x["batch"] != y["batch"]:
                    raise ValueError("batch mismatch")
    for arm, ck in states.items():
        for key, metrics in ck["metrics"].items():
            row = dict(arm=arm, step=key, seed=ck["config"]["seed"])
            row.update(decisions(ck["metrics"]["baseline"], metrics))
            row.update(extended(ck["metrics"]["baseline"], metrics, row))
            row.update({g+"."+k: v for g, group in metrics.items() for k, v in group.items()})
            rows.append(row)
            path = folder/f"{arm}_{key}_clips.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ck["clips"][key], allow_nan=False))
            tmp.replace(path)
        if ck["step"] == ck["config"]["total"]:
            width = ARMS[arm][0]
            model = build_model(ARCH, base_ch=width)
            model.load_state_dict(ck["model"])
            path = folder/f"{arm}.pt"
            tmp = path.with_suffix(".tmp")
            save_phase9_ckpt(tmp, model, ARCH, width, "non_voice", "specsub_soft")
            load_phase9_ckpt(tmp)
            tmp.replace(path)
    if rows:
        tmp = folder/"summary.tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(folder/"summary.csv")
        contrasts = []
        by_key = {(r["arm"], r["step"]): r for r in rows}
        for step in ("625", "1250"):
            for high, low in ("BA", "DC", "CA", "DB", "DA"):
                a, b = by_key.get((high, step)), by_key.get((low, step))
                if a and b:
                    diff = {k: a[k]-b[k] for k in a if "." in k}
                    contrasts.append(dict(step=step, pair=high+"-"+low, **diff))
        if contrasts:
            pd.DataFrame(contrasts).to_csv(tmp, index=False)
            tmp.replace(folder/"contrasts.csv")


class Operator(Colab):
    def __init__(self, folder):
        super().__init__(folder)
        self.name = "sm-b17-"+uuid.uuid4().hex[:10]

    def call(self, cmd, *args, **kwargs):
        for attempt in range(3):
            try:
                return super().call(cmd, *args, **kwargs)
            except subprocess.SubprocessError:
                if cmd != "upload" or attempt == 2:
                    raise
                time.sleep(5)

    def train_arm(self, folder, digest, arm, seed, total, previous):
        start, restore, state = previous
        folder.mkdir(parents=True, exist_ok=True)
        while start < total:
            if restore:
                self.call("upload", restore, "/content/restore.zip")
                self.execute(f"""import zipfile, hashlib
with open('/content/restore.zip','rb') as f:
    if hashlib.sha256(f.read()).hexdigest() != '{sha(restore)}':
        raise ValueError('restore SHA mismatch')
with zipfile.ZipFile('/content/restore.zip') as z:
    z.extract('out/state.pt','/content/b15')
""")
                restore = None
            end = min(total, start+(4 if total == 8 else 25))
            print("B17", arm, seed, start, "->", end, "/", total, flush=True)
            args = ["--arm", arm, "--seed", str(seed), "--start", str(start),
                    "--stop", str(end), "--total", str(total), "--bundle", digest]
            self.execute(f"""import subprocess, sys
subprocess.run([sys.executable, '-u', '-m', 'src.b17_train']+{args!r},
               cwd='/content/b15', check=True)
""")
            path = folder/f"step-{end:06}.zip"
            tmp, checksum = path.with_suffix(".partial"), path.with_suffix(".check")
            for attempt in range(3):
                try:
                    self.call("download", "/content/b15/block.sha256", checksum)
                    self.call("download", "/content/b15/block.zip", tmp)
                    new = check(tmp, checksum.read_text().strip(), digest, arm, seed, total, end)
                    if state and new["history"][:start] != state["history"]:
                        raise ValueError("history discontinuity")
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            checksum.replace(path.with_suffix(".sha256"))
            tmp.replace(path)
            state = new
            print("VERIFIED", path, state["history"][-1], flush=True)
            start = end
            if total == 8 and end == 4:
                self.execute("from pathlib import Path\nPath('/content/b15/out/state.pt').rename('/content/smoke.pt')")
                restore = path
        return state


def recover_partial(folder, digest, arm, seed, total):
    for path in folder.glob("step-*.partial"):
        step = int(path.stem.split("-")[1])
        checksum = path.with_suffix(".check")
        dest = path.with_suffix(".zip")
        if dest.exists() or not checksum.exists():
            continue
        try:
            check(path, checksum.read_text().strip(), digest, arm, seed, total, step)
        except Exception as exc:
            print("INVALID partial", path, repr(exc))
            continue
        shutil.copyfile(checksum, dest.with_suffix(".sha256"))
        path.replace(dest)
        print("RECOVERED", dest)


def operate(home, mode, seed):
    torch.set_num_threads(2)
    bundle = home/"bundle.zip"
    digest = bundle.with_suffix(".sha256").read_text().strip()
    jobs = []
    for phase, arms, s, total in (("smoke", "D", 45, 8), ("full", "ABCD", seed, 1250)):
        folder = home/phase/f"s{s}"
        states = {}
        for arm in arms:
            dest = folder/arm
            if mode == "recover":
                if (home/"active.json").exists():
                    raise RuntimeError("operator still active")
                recover_partial(dest, digest, arm, s, total)
            prev = (resume_point if mode == "run" else latest)(dest, digest, arm, s, total)
            print(phase, s, arm, prev[0], "/", total, flush=True)
            if prev[2]:
                states[arm] = prev[2]
            if prev[0] < total:
                jobs.append((dest, arm, s, total, prev, states))
        if mode != "status" and states:
            report(folder, states)
    if mode != "run" or not jobs:
        return
    if sha(bundle) != digest or shutil.disk_usage(home).free < 4*1024**3:
        raise ValueError("bundle SHA mismatch or insufficient disk")
    if home == HOME:
        from .b17_prepare import verify_artifacts
        verify_artifacts(home, digest)
    legacy = digest == "8ce7235e2d92cadf8f3fbd1e955b6c069887c32d24ce0db306ef9b0993360d18"
    with zipfile.ZipFile(bundle) as z:
        for path in z.namelist():
            if not path.startswith("src/"):
                continue
            local = Path(__file__).resolve().parents[1]/path
            original = z.read(path).decode("utf8").replace("\r\n", "\n")
            if legacy and path == "src/b17_train.py":
                # Only permit the canonical dtype change on the pinned Linux bundle.
                original = original.replace(".reshape(total, 16)", '.reshape(total, 16).astype("<i8", copy=False)')
            if original != local.read_text(encoding="utf8"):
                raise ValueError("worker sources changed since preparation: "+path)
    c = Operator(home)
    lock = home/"active.json"
    with lock.open("x") as f:
        json.dump(dict(name=c.name, config=c.prefix[-1]), f)
    attempted = False
    try:
        c.call("skill")
        sessions = c.call("sessions")
        usage = c.call("usage")
        if ("No active sessions found" not in sessions or not safe_balance(usage)
                or "Active assignments: 0" not in usage or "Usage rate: 0.00/hr" not in usage):
            raise RuntimeError("free idle account not confirmed")
        attempted = True
        c.call("new", "--gpu", "T4")
        if legacy:
            c.execute("import numpy as np\nif np.random.default_rng(45).permutation(1050).dtype.str != '<i8': raise RuntimeError('legacy worker needs Linux int64')")
        c.upload(bundle, digest)
        for dest, arm, s, total, prev, states in jobs:
            states[arm] = c.train_arm(dest, digest, arm, s, total, prev)
            report(dest.parent, states)
    finally:
        if attempted:
            try:
                c.call("stop")
            except subprocess.CalledProcessError:
                if "No active sessions found" not in c.call("sessions"):
                    raise
            if "["+c.name+"]" in c.call("sessions"):
                raise RuntimeError("verify session cleanup")
        lock.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("run", "status", "report", "recover"))
    p.add_argument("--seed", type=int, choices=(45, 46, 47), default=45)
    operate(HOME, **vars(p.parse_args()))
