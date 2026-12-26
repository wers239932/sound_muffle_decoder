"""Wait for sparse A/C, then resume the remaining B17 work from full bundle."""
import argparse
import ctypes
import time

from .b17_colab import HOME, Operator, latest, operate
from .b17_sparse_colab import send


def upload_verified(self, bundle, digest):
    self.execute("import torch\nif not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(): raise RuntimeError('T4 required')")
    send(self, bundle)
    self.execute(f'''from pathlib import Path
import hashlib, zipfile
p=Path('/content/stage.zip')
with p.open('rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest() != '{digest}': raise ValueError('source bundle SHA')
with zipfile.ZipFile(p) as z:
    z.extractall('/content/b15')
print('full source bundle verified and extracted')
''')


def wait_for_pid(pid):
    kernel=ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x00100000, False, pid)
    if handle:
        try:
            kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0xffffffff)
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))


def main(pid):
    print('waiting for sparse operator', pid, flush=True)
    wait_for_pid(pid)
    digest=(HOME/'bundle.sha256').read_text().strip()
    checks=[('smoke/s45/D','D',8),('full/s45/A','A',1250),('full/s45/C','C',1250)]
    for folder, arm, total in checks:
        step=latest(HOME/folder,digest,arm,45,total)[0]
        print('completed',folder,step,'/',total,flush=True)
        if step != total:
            raise RuntimeError('sparse run incomplete, no follow-up VM allocated')
    if (HOME/'active.json').exists():
        raise RuntimeError('active operator lock remains')
    Operator.upload=upload_verified
    print('resuming B/D with fully verified bundle',flush=True)
    operate(HOME,'run',45)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait-pid',type=int,required=True)
    main(p.parse_args().wait_pid)
