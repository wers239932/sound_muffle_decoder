"""Import only the four verified files from the private Sound Only bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from .sound_only_data import HOME, ROOT


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def install(archive):
    manifest=json.loads((ROOT/'results/metrics/sound_only_s45_data.json').read_text())
    if sha(archive)!=manifest['zip_sha256']:
        raise ValueError('archive checksum mismatch')
    HOME.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(archive) as z:
        for name in ('train.npy','train.json','val.npy','val.json'):
            target=HOME/name
            expected=manifest['files'][name]
            if target.exists():
                if sha(target)!=expected:
                    raise ValueError('conflicting file: '+str(target))
                continue
            temp=target.with_suffix(target.suffix+'.import')
            with z.open(name) as inp,temp.open('wb') as out:
                shutil.copyfileobj(inp,out)
            if sha(temp)!=expected:
                raise ValueError('corrupt '+name)
            temp.replace(target)
    print('verified',HOME)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    install(parser.parse_args().archive)
