"""Four-second Sound Only development panel for matched context trials."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .dataset import load_manifest
from .denoisers import apply_denoiser
from .prepare_bench_v4_real import ROOT, _build_pools, _make_v4_mixture

HOME = ROOT / "runs/sound_only_s45"
GROUPS = {
    "repeat": "footsteps keyboard_typing clock_tick door_wood_knock mouse_click",
    "impact": "glass_breaking can_opening door_wood_creaks fireworks clapping",
    "tonal": "siren car_horn clock_alarm church_bells engine chainsaw",
    "nature": "dog frog chirping_birds crow",
    "texture": "rain sea_waves wind",
}
PLAN = ["repeat"]*6 + ["impact"]*4 + ["tonal"]*3 + ["nature"]*2 + ["texture"] + ["clean"]*4
TARGET = slice(16000,32000)


def generate():
    HOME.mkdir(parents=True,exist_ok=True)
    pools = _build_pools(load_manifest())
    for key,field in [('speech','speaker'),('esc50','path')]:
        assert not {v[field] for v in pools[key]['train']} & {v[field] for v in pools[key]['val']}
    seen=set()
    for split,count,seed in [('val',200,1946),('train',1600,1945)]:
        dest=HOME/f'{split}.npy'
        if dest.exists():
            raise FileExistsError(dest)
        rng=np.random.default_rng(seed)
        plan=PLAN*(count//20)
        rng.shuffle(plan)
        a=np.lib.format.open_memmap(dest.with_suffix('.partial'),mode='w+',shape=(count,3,64000),dtype='float32')
        rows=[]
        for i,group in enumerate(plan):
            for _ in range(100):
                sub=pools.copy()
                source=''
                if group!='clean':
                    cat=str(rng.choice(GROUPS[group].split()))
                    options=[v for v in pools['esc50'][split] if v['category']==cat]
                    item=options[int(rng.integers(len(options)))]
                    source=Path(item['path']).name
                    sub['esc50']={split:[item]}
                key=int(rng.integers(2**32))
                snr=float(rng.choice([0,3,6,10,14]))
                d=_make_v4_mixture(sub,split,'clean' if group=='clean' else 'esc50_events',snr,64000,np.random.default_rng(key))
                if np.linalg.norm(d['speech'][TARGET])<.1: continue
                if source and np.linalg.norm(d['noise'][TARGET])<.1: continue
                x=apply_denoiser('specsub_soft',d['noisy'])
                h=hashlib.sha256(x.tobytes()).hexdigest()
                if h not in seen and np.isfinite(x).all(): break
            else: raise RuntimeError(group)
            seen.add(h)
            a[i]=np.stack([x,d['speech'],d['noise']])
            rows.append(dict(**d['meta'],group=group,file=source,key=key,sha=h))
            if (i+1)%100==0: print(split,i+1,flush=True)
        a.flush()
        del a
        dest.with_suffix('.json').write_text(json.dumps(rows))
        dest.with_suffix('.partial').replace(dest)


if __name__=='__main__':
    generate()
