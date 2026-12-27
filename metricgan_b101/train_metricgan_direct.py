"""Train direct TF inverse-mask CNN + ridge on authorized real local FIT/CAL mixtures.
CSV columns wav,speaker,noise_source,noise_creator,scene. Pre-scale real inputs per declared recipe.
No TEST manifest or audio supplied to this program. Do not distribute learned states or private data.
"""
import argparse,csv,json,os,pathlib
from pathlib import Path
def manifest(p):
    p=Path(p);out=[]
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if not r['speaker'] or not r['scene'] or bool(r['noise_source'])!=bool(r['noise_creator']):raise ValueError('Malformed source manifest')
            out.append(((p.parent/r['wav']).resolve(),r['speaker'],r['noise_source'],r['noise_creator'],r['scene']))
    if not out or len({v[0] for v in out})!=len(out) or len({v[4] for v in out})!=len(out):raise ValueError('Need distinct real scenes')
    return out
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','cal','model-dir','out-dir'):a.add_argument('--'+n,required=True)
    a.add_argument('--authorized-real-nonmusic',action='store_true',required=True);q=a.parse_args();O=Path(q.out_dir)
    if O.exists():a.error('Choose a new local output directory')
    T,C=manifest(q.fit),manifest(q.cal)
    for k in range(5):
        if {r[k] for r in T if r[k]}&{r[k] for r in C if r[k]}:a.error('FIT/CAL source overlap')
    os.environ['METRICGAN_MODEL_DIR']=str(Path(q.model_dir).resolve())
    import numpy as np,torch,soundfile as sf,metricgan_core as m
    from direct_core import features,teacher,reconstruct,Ridge,TinyMask,train_loss
    from metricgan_shape_core import rms,unit
    n=m.Front()
    def prepare(R):
        L=[]
        for path,sp,noise,creator,scene in R:
            x,sr=sf.read(path,dtype='float32')
            if sr!=16000 or x.shape!=(64000,) or not np.isfinite(x).all() or max(abs(x))>=1 or rms(x)<=1e-9:raise ValueError('Need clip-safe authorized real 4s native mono waveform')
            y=n.fwd(x)[0];F,Y,fl=features(n,y);t,w,u,_=teacher(n,x,Y,fl)
            L.append(dict(F=F,Y=Y,T=t,W=w,U=u,x=x,y=y,noisy=bool(noise)))
        return L
    A,B=prepare(T),prepare(C);rg=Ridge();rg.fit(A)
    torch.manual_seed(101520);net=TinyMask();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);rng=np.random.default_rng(101521)
    def batch(rows,key):return torch.from_numpy(np.stack([r[key] for r in rows]))
    def e(x,z):return rms(unit(z)*rms(x)-x)/max(rms(x),1e-12) if rms(z)>1e-12 else 1.
    best=-1e10;state=None;epoch0=None
    for epoch in range(1,7):
        net.train();P=rng.permutation(len(A))
        for i in range(0,len(A),2):
            rows=[A[j] for j in P[i:i+2]];opt.zero_grad(set_to_none=True);L=train_loss(net,batch(rows,'F'),batch(rows,'Y'),batch(rows,'T'),batch(rows,'W'),batch(rows,'U'),n.win);L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        net.eval();S=[];Q=[]
        for r in B:
            with torch.no_grad():g=net(torch.from_numpy(r['F'][None]))[0].numpy()
            z=reconstruct(n,r['Y'],g)*rms(r['y'])
            R=1-e(r['x'],z)**2/max(e(r['x'],r['y'])**2,1e-15);Q.append(R)
            if r['noisy']:S.append(R)
        if not S:raise ValueError('CAL must include noisy real mixtures')
        s=float(np.median(S)-.5*np.mean(np.array(Q)<-.10))
        if s>best+1e-12:best=s;epoch0=epoch;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print('CAL epoch',epoch, 'paired shape score',s)
    O.mkdir();torch.save(state,O/'local_net.pt')
    (O/'local_ridge.json').write_text(json.dumps({'ridge':rg.b.tolist(),'epoch':epoch0,'shape_core_sha256':m.sha(Path(__import__('direct_core').__file__)),'checkpoint_sha256':m.CKHASH,'warning':'Local only, no absolute level claim.'},indent=2),encoding='utf-8')
    print('Local FIT+CAL models saved. Freeze before independent OOF/TEST.')
if __name__=='__main__':main()
