"""Local operator for one paired Colab T4 experiment. No cloud calls on import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile

HOME = Path(__file__).resolve().parents[1]/"runs/b15"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(path, expected, seed, total, step, bundle):
    if sha(path) != expected:
        raise ValueError(f"SHA mismatch: {path}")
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != ["out/clips.json", "out/state.pt", "out/status.json"] or z.testzip():
            raise ValueError("incomplete checkpoint")
        info = json.loads(z.read("out/status.json"))
        cfg = info["config"]
        if (cfg["seed"], cfg["total"], info["step"], cfg["bundle"], cfg["device"]) != (
                seed, total, step, bundle, "cuda"):
            raise ValueError("checkpoint identity mismatch")
        if len(info["history"]) != step or not z.getinfo("out/state.pt").file_size:
            raise ValueError("missing history/state")
        if step == total and not all(f"{k}_{step}" in info["metrics"] for k in ("control", "quiet")):
            raise ValueError("missing final evaluation")
        return info


def latest(folder, seed, total, bundle):
    for path in sorted(folder.glob("step-*.zip"), reverse=True):
        step = int(path.stem.split("-")[1])
        try:
            info = validate(path, path.with_suffix(".sha256").read_text().strip(),
                            seed, total, step, bundle)
            return step, path, info
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
            print("INVALID", path, e, flush=True)
    return 0, None, None


def safe_balance(text):
    return re.findall(r"(?m)^Current balance: (.*)$", text) == ["0.00 compute units"]


class Colab:
    def __init__(self, folder):
        self.folder = folder
        self.name = "sm-b15-" + uuid.uuid4().hex[:10]
        self.prefix = ["colab", "--config", str(folder/"sessions.json")]

    def call(self, cmd, *args, timeout=300):
        argv = self.prefix + [cmd]
        if cmd not in ("sessions", "usage", "skill"):
            argv += ["-s", self.name]
        print(time.strftime("%H:%M:%S"), cmd, self.name, flush=True)
        result = subprocess.run(argv + list(map(str, args)), timeout=timeout, text=True,
                                encoding="utf8", errors="replace", stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        print(result.stdout, flush=True)
        result.check_returncode()
        return result.stdout

    def execute(self, code):
        path = self.folder/"remote.py"
        path.write_text(code, encoding="utf8")
        self.call("exec", "-f", path, timeout=1800)

    def upload(self, bundle, digest):
        self.execute("""import torch, scipy, numpy, pandas, sklearn, soundfile, tqdm, requests
if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name():
    raise RuntimeError('T4 required')
print(torch.__version__, torch.cuda.get_device_name())
""")
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp, bundle.open("rb") as f:
            parts = []
            while chunk := f.read(8*1024**2):
                path = Path(tmp)/f"b15-{len(parts):04d}.part"
                path.write_bytes(chunk)
                self.call("upload", path, "/content/"+path.name)
                parts.append(path.name)
                print("uploaded", f.tell(), "/", bundle.stat().st_size, flush=True)
        self.execute(f"""from pathlib import Path
import hashlib, zipfile, shutil
base = Path('/content')
with (base/'bundle.zip').open('wb') as dest:
    for name in {parts!r}:
        with (base/name).open('rb') as part:
            shutil.copyfileobj(part, dest)
with (base/'bundle.zip').open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != '{digest}':
        raise ValueError('bundle SHA mismatch')
with zipfile.ZipFile(base/'bundle.zip') as z:
    z.extractall(base/'b15')
""")

    def train(self, seed, total, block, digest, folder, previous):
        step, path, _ = previous
        if path:
            self.call("upload", path, "/content/restore.zip")
            self.execute(f"""import zipfile, hashlib
with open('/content/restore.zip','rb') as f:
    if hashlib.sha256(f.read()).hexdigest() != '{sha(path)}':
        raise ValueError('restore SHA mismatch')
with zipfile.ZipFile('/content/restore.zip') as z:
    z.extract('out/state.pt','/content/b15')
""")
        while step < total:
            end = min(step+block, total)
            print(f"seed {seed}: {step} -> {end}/{total}", flush=True)
            self.execute(f"""import subprocess, sys
subprocess.run([sys.executable, '-u', '-m', 'src.b15_train', '--seed', '{seed}',
                '--start', '{step}', '--stop', '{end}', '--total', '{total}',
                '--bundle', '{digest}'], cwd='/content/b15', check=True)
""")
            dest = folder/f"step-{end:06}.zip"
            tmp = dest.with_suffix(".partial")
            check = dest.with_suffix(".check")
            for attempt in range(3):
                try:
                    self.call("download", "/content/b15/block.sha256", check)
                    self.call("download", "/content/b15/block.zip", tmp)
                    info = validate(tmp, check.read_text().strip(), seed, total, end, digest)
                    break
                except (OSError, subprocess.SubprocessError, ValueError, zipfile.BadZipFile):
                    if attempt == 2:
                        raise
                    time.sleep(5)
            check.replace(dest.with_suffix(".sha256"))
            tmp.replace(dest)
            print("VERIFIED", dest, info["history"][-1], flush=True)
            step = end
            if total == 8 and step == 4:
                # Force the smoke test to use a downloaded checkpoint.
                self.execute("from pathlib import Path\nPath('/content/b15/out').rename('/content/b15/smoke_first')")
                return self.train(seed, total, block, digest, folder, (step, dest, info))
        self.execute(f"from pathlib import Path\nPath('/content/b15/out').rename('/content/b15/done_{seed}')")


def operate(home, mode, status=False, block=None):
    if mode == "smoke" and block not in (None, 4):
        raise ValueError("smoke requires two 4-step blocks")
    bundle = home/"bundle.zip"
    digest = bundle.with_suffix(".sha256").read_text().strip()
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid bundle hash")
    total, seeds = (8, [45]) if mode == "smoke" else (1080, [45, 46])
    folder = home/mode
    pending = []
    for seed in seeds:
        dest = folder/f"s{seed}"
        prev = latest(dest, seed, total, digest)
        print(mode, seed, prev[0], "/", total, flush=True)
        if prev[0] < total:
            if not prev[0] and any(dest.glob("step-*.zip")) and not status:
                raise ValueError("no usable checkpoint, preserve files and inspect")
            pending.append((seed, dest, prev))
    if status or not pending:
        return
    if sha(bundle) != digest or shutil.disk_usage(home).free < 3*1024**3:
        raise ValueError("bad bundle or less than 3 GiB free")
    if mode == "full" and latest(home/"smoke/s45", 45, 8, digest)[0] != 8:
        raise RuntimeError("first complete smoke on this bundle")
    folder.mkdir(parents=True, exist_ok=True)
    lock = home/"active.json"
    c = Colab(folder)
    with lock.open("x") as f:
        json.dump(dict(name=c.name, config=c.prefix[-1]), f)
    attempted = False
    try:
        c.call("skill")
        c.call("sessions")
        if not safe_balance(c.call("usage")):
            raise RuntimeError("cannot confirm displayed zero balance")
        attempted = True
        c.call("new", "--gpu", "T4")
        c.upload(bundle, digest)
        for seed, dest, prev in pending:
            dest.mkdir(exist_ok=True)
            c.train(seed, total, block or (4 if mode == "smoke" else 45), digest, dest, prev)
    finally:
        if attempted:
            try:
                c.call("stop")
            except subprocess.CalledProcessError as exc:
                if f"Session '{c.name}' not found" not in (exc.stdout or ""):
                    raise
            finally:
                sessions = c.call("sessions")
            if f"[{c.name}]" in sessions:
                raise RuntimeError("session still active")
        lock.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--block", type=int, choices=(4, 15, 45))
    parser.add_argument("--home", type=Path, default=HOME)
    a = parser.parse_args()
    operate(a.home.resolve(), a.mode, a.status, a.block)
