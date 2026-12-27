"""One-time export of the three local B80 sklearn forests to data-only NumPy arrays. No general unpickling.
Not required for inference. Only the original SHA-pinned project artifact is accepted.
"""
import argparse,hashlib,sys
from pathlib import Path
import numpy as np
MODEL_SHA='e876ce4f05f67d4d0ba14f57e723af0569177912ba297a543dad3cfe6717d85d'
def convert(src,dst):
 import joblib
 assert hashlib.sha256(src.read_bytes()).hexdigest()==MODEL_SHA,'Refuse unverified serialized object'
 fit=joblib.load(src);dump_datamodel(fit,dst)
def dump_datamodel(fit,dst):
 K=list(fit);assert set(K)=={'primary','gain','stat'}
 out={}
 for k in ['primary','gain','stat']:
  model=fit[k];offset=0;roots=[];L=[];R=[];I=[];TH=[];V=[]
  for tree in model.estimators_:
   a=tree.tree_;roots.append(offset);L.append(np.where(a.children_left<0,-1,a.children_left+offset).astype('int32'));R.append(np.where(a.children_right<0,-1,a.children_right+offset).astype('int32'));I.append(a.feature.astype('int32'));TH.append(a.threshold.astype('float64'));v=a.value[:,0,:] if k=='stat' else a.value[:,:,0]
   if k=='stat':v=v/v.sum(1,keepdims=True).clip(1e-20)
   V.append(v.astype('float64'));offset+=a.node_count
  for key,arr in [('roots',np.asarray(roots,'int32')),('left',np.concatenate(L)),('right',np.concatenate(R)),('ft',np.concatenate(I)),('th',np.concatenate(TH)),('value',np.concatenate(V)),('nfeat',np.array([model.n_features_in_],'int32'))]:out[k+'_'+key]=arr
 with dst.open('xb') as h:np.savez_compressed(h,**out)
 print(dst.name,hashlib.sha256(dst.read_bytes()).hexdigest(),dst.stat().st_size)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('trusted_original',type=Path);ap.add_argument('numeric_npz',type=Path);o=ap.parse_args();convert(o.trusted_original,o.numeric_npz)