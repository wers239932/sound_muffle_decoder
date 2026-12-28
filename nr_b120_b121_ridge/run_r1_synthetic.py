"""Public synthetic-only runner template. No waveform or learned state is saved."""
import json
from pathlib import Path
import numpy as np, scipy, noisereduce as nr
from importlib.metadata import version
from r1_core import make,score,summarize
def main():
 assert np.__version__=='2.2.6' and scipy.__version__=='1.15.3' and version('noisereduce')=='3.0.3'
 f=json.loads((Path(__file__).parent/'R1_PROTOCOL.json').read_bytes())
 rows=[]
 for r in f['roster']:
  x,y=make(r)
  for m in ('proxy','default','stationary'):
   yy=y if m=='proxy' else nr.reduce_noise(y=x,sr=16000,**({'stationary':True} if m=='stationary' else {}))
   rows.append(score(r,m,x,yy))
 summary={m:summarize(rows,m) for m in ('proxy','default','stationary')}
 stock=[r for r in rows if r['mode']!='proxy']
 gains=[r['metrics']['Y']['e']-r['metrics']['R1']['e'] for r in stock]
 print(json.dumps(dict(status='public_synthetic_template',summary=summary,stock_combined_gain_mean=float(np.mean(gains)),stock_combined_gain_median=float(np.median(gains))),indent=2,allow_nan=False))
if __name__=='__main__':main()
