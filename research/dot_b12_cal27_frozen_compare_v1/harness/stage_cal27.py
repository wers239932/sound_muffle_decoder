"""Safe exact staging of approved CAL27 private archive; never open other audio."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,io,json,os,wave,zipfile,stat
ZIP_SHA='b4b045214fc1be30301e31ea71b56544e547a4e2fd01003f9fa51e0f5a0deb76'
ZIP_BYTES=4093934
MANIFEST_SHA='3581136c9aac7253333bf1f29710d83caa1f3b6a1959fb3d496fe3f16c5b39d2'
SEL_SHA='7b2fb93887c6d7a89bd41ee4c8988743490f6698c794494d6a8085eb59b6d517'
PREFIX='B12_CAL27_PRIVATE_DATA/'
CAL='future_cal_candidate'
def sha(b):return hashlib.sha256(b).hexdigest()
def load_root(root):
 root=Path(root).resolve();sel=root/'FROZEN_CAL_SELECTION_PRIVATE.json';mf=root/'PRIVATE_TRANSFER_MANIFEST.json'
 if sha(sel.read_bytes())!=SEL_SHA or sha(mf.read_bytes())!=MANIFEST_SHA:raise ValueError('wrong private selection/transfer manifest')
 s=json.loads(sel.read_bytes());m=json.loads(mf.read_bytes())
 if m['schema']!='B12_CAL27_private_transfer_v1' or m['selection_sha256']!=SEL_SHA or m['role']!=CAL or m['wav_count']!=27 or m['unique_adult_speaker_groups']!=27 or m['unselected_wavs_opened'] or m['other_role_wavs_opened'] or not m['no_new_downloads'] or not m['no_activity_reselection']:raise ValueError('manifest identity')
 if len(s['full_selected'])!=27 or len(m['rows'])!=27:raise ValueError('manifest cardinality')
 expected={'FROZEN_CAL_SELECTION_PRIVATE.json','PRIVATE_TRANSFER_MANIFEST.json','README_PRIVATE_RU.txt'}
 total=0
 for r,v in zip(s['full_selected'],m['rows']):
  if r['ordinal']!=v['ordinal'] or r['prospective_role']!=CAL or r['age']<18 or v['prospective_role']!=CAL or not v['adult']:raise ValueError('non-CAL body')
  for a,b in [('relative_wav','relative_wav'),('raw_sha256','raw_sha256'),('decoded_pcm_sha256','decoded_pcm_sha256'),('decoded_sample_count','decoded_sample_count'),('receipt_sha256','original_receipt_sha256'),('size_bytes','bytes')]:
   if r[a]!=v[b]:raise ValueError('receipt join')
  rel=PurePosixPath(r['relative_wav'])
  if rel.is_absolute() or '..' in rel.parts or rel.suffix!='.wav' or rel.parts[0] not in ('private_pilot_wav','private_scale_blocks'):raise ValueError('unsafe relative WAV')
  if rel.as_posix() in expected:raise ValueError('duplicate WAV')
  expected.add(rel.as_posix())
  p=root.joinpath(*rel.parts)
  if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):raise ValueError('unsafe selected WAV')
  b=p.read_bytes();total+=len(b)
  if len(b)!=v['bytes'] or sha(b)!=v['raw_sha256'] or hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=r['git_blob_sha1']:raise ValueError('raw/Git WAV identity')
  with wave.open(io.BytesIO(b),'rb') as w:
   if (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getcomptype(),w.getnframes())!=(1,2,16000,'NONE',v['decoded_sample_count']):raise ValueError('PCM geometry')
   pcm=w.readframes(w.getnframes())
   if sha(pcm)!=v['decoded_pcm_sha256']:raise ValueError('PCM parity')
 actual=set()
 for p in root.rglob('*'):
  if p.is_symlink():raise ValueError('symlink in CAL root')
  if p.is_file():actual.add(p.relative_to(root).as_posix())
 if actual!=expected or len(actual)!=30 or total!=m['total_wav_bytes']:raise ValueError('unexpected file/unselected WAV in isolated CAL root')
 print('CAL27 exact private transfer verified (27 selected, 30 files, raw/PCM bytes), no extra WAV')
 return sel
def stage(zp,dest):
 zp=Path(zp);dest=Path(dest).resolve();tmp=dest.with_name(dest.name+'.partial')
 if dest.exists() or tmp.exists():raise ValueError('fresh staging dir required; preserve partial')
 if zp.stat().st_size!=ZIP_BYTES or sha(zp.read_bytes())!=ZIP_SHA:raise ValueError('wrong CAL27 archive')
 with zipfile.ZipFile(zp) as z:
  if z.testzip() is not None or len(z.namelist())!=30 or len(set(z.namelist()))!=30:raise ValueError('ZIP CRC/inventory')
  sel=z.read(PREFIX+'FROZEN_CAL_SELECTION_PRIVATE.json');mf=z.read(PREFIX+'PRIVATE_TRANSFER_MANIFEST.json')
  if sha(sel)!=SEL_SHA or sha(mf)!=MANIFEST_SHA:raise ValueError('ZIP exact manifests')
  m=json.loads(mf);expected={PREFIX+r['relative_wav'] for r in m['rows']}|{PREFIX+'FROZEN_CAL_SELECTION_PRIVATE.json',PREFIX+'PRIVATE_TRANSFER_MANIFEST.json',PREFIX+'README_PRIVATE_RU.txt'}
  if set(z.namelist())!=expected:raise ValueError('ZIP extra/missing WAV')
  tmp.mkdir()
  for info in z.infolist():
   rel=PurePosixPath(info.filename.removeprefix(PREFIX))
   if not info.filename.startswith(PREFIX) or rel.is_absolute() or '..' in rel.parts or stat.S_ISLNK((info.external_attr>>16)&0o170000):raise ValueError('unsafe archive member')
   target=tmp.joinpath(*rel.parts);target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as w:w.write(z.read(info))
  load_root(tmp)
 os.replace(tmp,dest)
 print('Exact CAL-only root staged in fresh directory. No optimizer/model run.')
if __name__=='__main__':
 p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True);a=sp.add_parser('stage');a.add_argument('--zip',type=Path,required=True);a.add_argument('--dest',type=Path,required=True)
 a=sp.add_parser('verify');a.add_argument('--cal-root',type=Path,required=True)
 a=p.parse_args();stage(a.zip,a.dest) if a.cmd=='stage' else load_root(a.cal_root)
