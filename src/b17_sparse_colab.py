"""Resume B17 using verified, exact subsets from the immutable B17 bundle.

The bundle digest identifies the source, not the transmitted subsets.  Per-file
and per-row hashes in the transport manifests identify bytes actually sent.
Only D smoke and A/C use this sparse staging method.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

import numpy as np

from .b15_colab import safe_balance, sha
from .b17_colab import HOME, Operator, resume_point, report
from .b17_prepare import verify_artifacts
from .b17_train import schedule


def build(digest, needed=('smoke', 'small')):
    source = HOME / "bundle.zip"
    verify_artifacts(HOME, digest)
    out = HOME / "sparse_transport"
    out.mkdir(exist_ok=True)
    train = np.load(HOME / "train.npy", mmap_mode="r")
    stages = {"smoke": sorted(set(schedule(10000, 45, 8).flatten().tolist())),
              "small": list(range(1050))}
    for stage, ids in stages.items():
        if stage not in needed:
            continue
        path = out / (stage + ".zip")
        tmp = path.with_suffix(".tmp")
        rows = np.asarray(train[ids])
        rowhash = [hashlib.sha256(r.tobytes()).hexdigest() for r in rows]
        manifest = dict(source_bundle_sha256=digest, stage=stage, indices=ids, row_sha256=rowhash,
                        source_train_sha256=sha(HOME / "train.npy"), files={})
        with tempfile.TemporaryDirectory(dir=out) as td:
            data = Path(td) / "rows.npy"
            np.save(data, rows, allow_pickle=False)
            manifest["files"]["rows.npy"] = sha(data)
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as dst:
                dst.write(data, "rows.npy")
                if stage == needed[0]:
                    with zipfile.ZipFile(source) as src:
                        for info in src.infolist():
                            if info.filename in ("train.npy", "manifest.jsonl"):
                                continue
                            value = src.read(info)
                            dst.writestr(info.filename, value)
                            manifest["files"][info.filename] = hashlib.sha256(value).hexdigest()
                dst.writestr("transport.json", json.dumps(manifest, sort_keys=True))
        tmp.replace(path)
        (out / (stage + ".sha256")).write_text(sha(path))
        print("built", stage, len(ids), path.stat().st_size, sha(path), flush=True)
    return out


def send(c, path):
    """Upload smaller retryable parts and verify each batch while appending."""
    expected = sha(path)
    c.execute("from pathlib import Path\np=Path('/content/stage.zip')\np.unlink(missing_ok=True)")
    with tempfile.TemporaryDirectory(dir=HOME) as tmp, path.open("rb") as inp:
        count = 0
        while True:
            parts = []
            for _ in range(4):
                data = inp.read(4 * 1024**2)
                if not data:
                    break
                p = Path(tmp) / (f"part-{count:05}.bin")
                p.write_bytes(data)
                c.call("upload", p, "/content/" + p.name)
                parts.append((p.name, hashlib.sha256(data).hexdigest()))
                count += 1
            if not parts:
                break
            c.execute(f'''from pathlib import Path
import hashlib
with Path('/content/stage.zip').open('ab') as out:
    for name, expected in {parts!r}:
        p=Path('/content')/name
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('transport part SHA')
        out.write(data)
        p.unlink()
print('verified transport bytes', Path('/content/stage.zip').stat().st_size)
''')
            print("sent", path.name, inp.tell(), "/", path.stat().st_size, flush=True)
    c.execute(f'''from pathlib import Path
import hashlib
with Path('/content/stage.zip').open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != '{expected}': raise ValueError('stage SHA')
''')


def extract(c, stage, digest):
    c.execute(f'''from pathlib import Path
import hashlib, json, zipfile, numpy as np
base=Path('/content/b15'); base.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/stage.zip') as z:
    m=json.loads(z.read('transport.json'))
    if m['source_bundle_sha256'] != '{digest}' or m['stage'] != '{stage}': raise ValueError('source identity')
    for name, expected in m['files'].items():
        value=z.read(name)
        if hashlib.sha256(value).hexdigest()!=expected: raise ValueError('file SHA '+name)
        if name != 'rows.npy':
            p=base/name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(value)
    z.extract('rows.npy','/content')
rows=np.load('/content/rows.npy',mmap_mode='r')
if len(rows)!=len(m['indices']): raise ValueError('wrong row count')
path=base/'train.npy'
if not path.exists():
    target=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(10000,3,32000))
else:
    target=np.load(path,mmap_mode='r+')
for i,(idx,expected) in enumerate(zip(m['indices'],m['row_sha256'],strict=True)):
    if hashlib.sha256(rows[i].tobytes()).hexdigest()!=expected: raise ValueError('row SHA')
    target[idx]=rows[i]
target.flush()
(base/('transport-'+m['stage']+'.json')).write_text(json.dumps(m))
Path('/content/rows.npy').unlink()
print('verified rows', m['stage'], len(rows))
''')


def guard(c, phase, total, n):
    c.execute(f'''import sys, json, hashlib, numpy as np
from pathlib import Path
sys.path.insert(0,'/content/b15')
from src.b17_train import schedule
base=Path('/content/b15')
m=json.loads((base/'transport-{phase}.json').read_text())
expected=dict(zip(m['indices'], m['row_sha256'], strict=True))
ids=set(schedule({n},45,{total}).flatten().tolist())
if not ids.issubset(expected): raise ValueError('missing training indices')
arr=np.load(base/'train.npy',mmap_mode='r')
for i in ids:
    if hashlib.sha256(arr[i].tobytes()).hexdigest()!=expected[i]: raise ValueError('training row mismatch')
print('verified required indices',len(ids))
''')


def run():
    digest=(HOME/'bundle.sha256').read_text().strip()
    smoke = resume_point(HOME/'smoke/s45/D', digest, 'D', 45, 8)
    full = HOME/'full/s45'
    prior = {a: resume_point(full/a, digest, a, 45, 1250) for a in 'AC'}
    needed = []
    if smoke[0] < 8:
        needed.append('smoke')
    if any(v[0] < 1250 for v in prior.values()):
        needed.append('small')
    if not needed:
        return
    out = build(digest, needed)
    c=Operator(HOME)
    c.prefix=['colab','--config',str(HOME/'sparse_sessions.json')]
    lock=HOME/'active.json'
    with lock.open('x') as f:
        json.dump(dict(name=c.name,config=c.prefix[-1],transport='sparse'),f)
    attempted=False
    try:
        sessions=c.call('sessions')
        usage=c.call('usage')
        if ('No active sessions found' not in sessions or not safe_balance(usage)
                or 'Active assignments: 0' not in usage or 'Usage rate: 0.00/hr' not in usage):
            raise RuntimeError('free idle account not confirmed')
        attempted=True
        c.call('new','--gpu','T4')
        c.execute("import torch, numpy as np\nif not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(): raise RuntimeError('T4 required')\nif np.random.default_rng(45).permutation(1050).dtype.str != '<i8': raise RuntimeError('legacy requires int64')\nprint(torch.cuda.get_device_name())")
        if 'smoke' in needed:
            send(c, out/'smoke.zip')
            extract(c, 'smoke', digest)
            guard(c, 'smoke', 8, 10000)
            c.train_arm(HOME/'smoke/s45/D', digest, 'D', 45, 8, smoke)
        if 'small' in needed:
            send(c, out/'small.zip')
            extract(c, 'small', digest)
            guard(c, 'small', 1250, 1050)
            states = {a: v[2] for a, v in prior.items() if v[0] == 1250}
            for arm, prev in prior.items():
                if prev[0] < 1250:
                    states[arm] = c.train_arm(full/arm, digest, arm, 45, 1250, prev)
                    report(full, states)
    finally:
        if attempted:
            try:
                c.call('stop')
            except subprocess.CalledProcessError:
                if 'No active sessions found' not in c.call('sessions'):
                    raise
            if '['+c.name+']' in c.call('sessions'):
                raise RuntimeError('session still active')
        lock.unlink()


if __name__ == '__main__':
    run()
