"""One authorized, retrospective frozen-estimator run. No network, saved audio or per-row outputs."""
import argparse
import hashlib
import io
import json
import os
import re
import platform
import shutil
import sys
import threading
import time
import wave
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE='f65f29376b1da7884ca30fa4a8ff18d724487c3c'
B94_SHA='d8dbce14687a1d59944c3dafde9b88754613fda344c03a99aaf061a47f679fb6'
V1_SHA='67f697096fea45158cdce28bebf21c3cee36527ba9b73abb5f5885a90d35886f'
CK_SHA='147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f'
HP_SHA='7bcc0835243c27f78907de0df27bc5f33d533a675787ab2eff34188404ea225a'
DEPS={'metricgan_router/metricgan_core.py':'e99b5a2d53c45d14301e3f536b7d2f6702179862626ec680849ad472e0194517','metricgan_router/metricgan_shape_core.py':'eb125fb9183e704aa6d6964dc8d4582693ff0180f290cd86dcdccafbc29822f7','metricgan_b94/metricgan_iterate.py':'1e9c07d24adc60aab34f2e09ffdf99f46aa6a5ed652e81c5670b2ac48949d268'}
VERSIONS={'torch':'2.7.0','torchaudio':'2.7.0','speechbrain':'1.0.3','numpy':'2.2.6','scipy':'1.15.3','soundfile':'0.13.1'}
PREVIOUS_LOCK_SHA='aeb56f911db76dacbf8e3c2578e9f35d7c3fbbf32c323c5b61b22815b04b971c'
V2_LOCK_SHA='3bde1f5cee64961238573a7ad459938cf38db5e31fd57ed8cc07854f486f6c12'
V2_STOP_SHA='d415b08c5694aacce17afff2d62fa865485531a0d9994fa65bc9385319b2cad6'
STAGES=('bootstrap','lock_verified','metadata_verified','overlay_verified','import_numpy','import_metricgan_core','import_shape','import_iterate','import_metrics','cpu_guard','native_model_init','estimator_state_init','scoring','aggregation','output_committed')
CURRENT_STAGE='bootstrap'
def stage(name):
    global CURRENT_STAGE
    CURRENT_STAGE=name
    print('B107_STAGE '+name,flush=True)
N=256000
CENTER=slice(96000,160000)

class Stop(Exception):
    """All messages are fixed codes; do not include private file names/metadata."""

def req(ok, msg):
    if not ok: raise Stop(msg)

def file_hash(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def jread(p):
    return json.loads(p.read_bytes())

def available_ram():
    if os.name=='nt':
        import ctypes as C
        class Stat(C.Structure):
            _fields_=[('length',C.c_ulong),('load',C.c_ulong)]+[(n,C.c_ulonglong) for n in ('totalPhys','availPhys','totalPage','availPage','totalVirt','availVirt','freeExt')]
        st=Stat();st.length=C.sizeof(st)
        req(bool(C.windll.kernel32.GlobalMemoryStatusEx(C.byref(st))),'memory_measurement')
        return int(st.availPhys)
    return int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024

def no_other_python(allowed=()):
    own={os.getpid(),*map(int,allowed)}
    if os.name=='nt':
        # Native process inventory works without WMI and reveals no command lines.
        import ctypes as C
        from ctypes import wintypes as W
        class Entry(C.Structure):
            _fields_=[('size',W.DWORD),('usage',W.DWORD),('pid',W.DWORD),('heap',C.c_size_t),('mod',W.DWORD),('threads',W.DWORD),('parent',W.DWORD),('priority',W.LONG),('flags',W.DWORD),('exe',W.WCHAR*260)]
        k=C.WinDLL('kernel32',use_last_error=True)
        k.CreateToolhelp32Snapshot.argtypes=[W.DWORD,W.DWORD];k.CreateToolhelp32Snapshot.restype=W.HANDLE
        for fn in (k.Process32FirstW,k.Process32NextW):fn.argtypes=[W.HANDLE,C.POINTER(Entry)];fn.restype=W.BOOL
        k.CloseHandle.argtypes=[W.HANDLE];k.CloseHandle.restype=W.BOOL
        snap=k.CreateToolhelp32Snapshot(2,0);req(snap not in (None,C.c_void_p(-1).value),'process_inventory')
        try:
            entry=Entry();entry.size=C.sizeof(entry)
            ok=k.Process32FirstW(snap,C.byref(entry));req(bool(ok),'process_inventory')
            while ok:
                if entry.pid not in own and entry.exe.lower().startswith(('python','ffmpeg')) and entry.exe.lower().endswith('.exe'):return False
                ok=k.Process32NextW(snap,C.byref(entry))
            req(C.get_last_error()==18,'process_inventory')
            return True
        finally:k.CloseHandle(snap)
    return not any((p/'comm').read_text().strip() in ('python','python3','python3.11','ffmpeg') for p in Path('/proc').glob('[0-9]*') if int(p.name) not in own and (p/'comm').is_file())

def bounded_memory():
    req(available_ram()>=4*2**30,'less_than_4_GiB_available')

def guard(supervisor_pid):
    bounded_memory()
    req(no_other_python((supervisor_pid,)),'concurrent_local_compute')

def run(args):
    start=time.perf_counter()
    stage('bootstrap')
    req(args.supervisor_pid>0 and args.supervisor_pid==os.getppid(),'requires_own_supervisor')
    check=lambda:guard(args.supervisor_pid)
    req(args.authorize_local_physical_numeric_only,'missing_explicit_permit')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1')
    req(sys.version_info[:2]==(3,11),'python_version');sys.dont_write_bytecode=True
    lock_path=Path(args.private_lock).resolve(strict=True)
    req(len(args.lock_sha256)==64 and file_hash(lock_path)==args.lock_sha256,'wrong_preapproved_private_lock')
    lock=jread(lock_path)
    req(lock['base_commit']==BASE and lock['role']=='RETROSPECTIVE_LOCKED_38_NO_FIT_NO_REPLACEMENT','wrong_lock_role')
    req(lock['previous_lock_sha']==PREVIOUS_LOCK_SHA and file_hash(lock_path.parent/'run_lock_private.json')==PREVIOUS_LOCK_SHA,'original_lock_provenance')
    req(lock['v2_lock_sha']==V2_LOCK_SHA and file_hash(lock_path.parent/'run_lock_v2_private.json')==V2_LOCK_SHA and lock['v2_stop_sha']==V2_STOP_SHA and file_hash(lock_path.parent/'supervisor_receipt_private.json')==V2_STOP_SHA,'v2_STOP_provenance')
    former=jread(lock_path.parent/'run_lock_v2_private.json')
    req(all(file_hash(lock_path.parent/'v2_source_snapshot_private'/k)==v for k,v in former['source_hashes'].items()),'v2_source_provenance')
    # External supervisor also checks the revised lock before launch.
    # All artifact paths below are explicit in the owner's local-only lock. Never print them.
    paths={k:Path(v).resolve(strict=True) for k,v in lock['paths'].items()}
    req(set(paths)=={'manifest','license_manifest','b94','v1','model_dir','existing_deps','existing_fallback'},'locked_path_schema')
    public_hashes={k:file_hash(ROOT/k) for k in DEPS}
    req(public_hashes==DEPS,'historical_source_digest')
    source_hashes={p:file_hash(HERE/p) for p in ('B107_PRE.md','run_b107.py','metrics.py','supervise_b107.py','dependency_overlay.py')}
    req(source_hashes==lock['source_hashes'],'run_source_digest')
    stage('lock_verified')
    req(file_hash(paths['b94'])==B94_SHA and file_hash(paths['v1'])==V1_SHA,'estimator_digest')
    req(file_hash(paths['model_dir']/'enhance_model.ckpt')==CK_SHA and file_hash(paths['model_dir']/'hyperparams.yaml')==HP_SHA,'native_model_digest')
    req(file_hash(paths['manifest'])==lock['manifest_sha'] and file_hash(paths['license_manifest'])==lock['license_manifest_sha'],'locked_metadata_digest')
    original=jread(paths['license_manifest']);m=jread(paths['manifest'])
    req('CC BY 4.0' in original['license'] and original['license_link']=='https://groups.inf.ed.ac.uk/ami/download/','unexpected_source_rights')
    allrows=m['rows'];g=[r['group'] for r in allrows];s=[r['site'] for r in allrows]
    req(m['registered']==40 and len(m['unavailable'])==2 and len(allrows)==38 and len(set(g))==5 and sorted(Counter(s).values())==[8,8,22],'unexpected_panel')
    req(len(set((r['group'],r['stratum']) for r in allrows))==38 and len(set((r['group'],r['site']) for r in allrows))==5,'team_structure')
    anchor={(r['group'],r['stratum']):(r['sha256'],r['site']) for r in original['rows']}
    req(len(anchor)==40 and all(anchor[(r['group'],r['stratum'])]==(r['sha256'],r['site']) for r in allrows),'prior_center_manifest_membership')
    mat=paths['manifest'].parent
    allowed=(mat/'licensed_local_only').resolve(strict=True)
    source_paths=[]
    for r in allrows:
        p=(mat/r['file16']).resolve(strict=True)
        req(p.is_relative_to(allowed) and p.is_file() and not p.is_symlink() and p.stat().st_size==512044 and r['frames_continuous']==N and r['frames']==64000 and r['sample_rate']==16000,'file_metadata')
        source_paths.append(p)
    req(len(set(source_paths))==38,'duplicate_observations')
    out=Path(args.out).resolve()
    req(out.parent==lock_path.parent and out.name=='B107_AGGREGATES_v3.json' and not out.exists(),'exclusive_new_output_only')
    req(shutil.disk_usage(out.parent).free>=16*2**20,'insufficient_output_space')
    check()
    stage('metadata_verified')
    # Preauthorized matching local libraries. No package installation or downloads.
    sys.path.insert(0,str(paths['existing_deps']));sys.path.append(str(paths['existing_fallback']))
    sys.path.insert(0,str(ROOT/'metricgan_b94'));sys.path.insert(0,str(ROOT/'metricgan_router'));sys.path.insert(0,str(HERE))
    os.environ['METRICGAN_MODEL_DIR']=str(paths['model_dir'])
    from dependency_overlay import verify_overlay, VERSIONS as OVERLAY_VERSIONS
    overlay=verify_overlay(lock_path.parent,lock['overlay_manifest_sha'])
    sys.path.insert(0,str(overlay))
    stage('overlay_verified')
    from importlib.metadata import version
    versions=VERSIONS|OVERLAY_VERSIONS
    observed_versions={k:version(k) for k in versions}
    req(all(observed_versions[k].split('+')[0]==val for k,val in versions.items()),'dependency_version')
    stage('import_numpy')
    import numpy as np
    stage('import_metricgan_core')
    import metricgan_core as core
    stage('import_shape')
    from metricgan_shape_core import Shape,rms,unit
    stage('import_iterate')
    from metricgan_iterate import rawstep
    stage('import_metrics')
    from metrics import row_scores,aggregate
    stage('cpu_guard')
    req(core.torch.get_num_threads()==1 and core.torch.get_num_interop_threads()==1 and not core.torch.cuda.is_available(),'CPU_only')
    check()
    stage('native_model_init')
    n=core.Front()
    check()
    stage('estimator_state_init')
    bb=jread(paths['b94']);vv=jread(paths['v1'])
    req(bb['selected']=='mixed_equal' and bb['selected_shape_depth']==1,'wrong_B94_lock')
    h=Shape(n);h.unpack(bb['models']['mixed_equal']);v1=core.Blind(n);v1.unpack(vv['state'])
    # Only result of the native denoiser enters these functions. Pose/corpus/room/gain and X never do.
    def b94(y):
        c=h.extract(y);u,a=h.rawshape(c);prior=u*a
        return unit(rawstep(n,prior,unit(y),prior,a))*rms(y)
    def predict(y):
        raw=v1.predict(y)['hybrid_Yonly']
        return dict(Y=y,fixed_x2=2*y,V1_raw=raw,V1_shape=unit(raw)*rms(y),B94=b94(y))
    full=[];center=[];done=0
    stage('scoring')
    for i,(r,p) in enumerate(zip(allrows,source_paths)):
        check()
        data=p.read_bytes()
        req(sha(data)==r['sha16'],'official_local_clip_digest')
        with wave.open(io.BytesIO(data),'rb') as wf:
            req((wf.getnchannels(),wf.getsampwidth(),wf.getframerate(),wf.getnframes(),wf.getcomptype())==(1,2,16000,N,'NONE'),'PCM_input_geometry')
            pcm=wf.readframes(N)
        x=np.frombuffer(pcm,dtype='<i2').astype(np.float64)/32768.
        req(np.isfinite(x).all() and np.linalg.norm(x)>1e-12,'invalid_source')
        # Sole native reference-to-observation call; no second D(X) for isolated center.
        y=n.official(x);done+=1
        req(y.shape==(N,) and np.isfinite(y).all() and np.max(np.abs(y))>1e-7 and np.max(np.abs(y))<1.0001,'native_output_geometry_or_silence')
        pred=predict(y)
        cy=y[CENTER].copy()
        cp={k:z[CENTER] for k,z in pred.items()}
        cp['B94_center4_from_native16_Y']=b94(cy)
        # Even in this test harness, trajectory of a blind method is fixed before scoring.
        for z in pred.values():req(z.shape==(N,) and np.isfinite(z).all(),'nonfinite_full_estimate')
        for z in cp.values():req(z.shape==(64000,) and np.isfinite(z).all(),'nonfinite_center_estimate')
        req(abs(rms(pred['B94'])/rms(y)-1)<1e-7 and abs(rms(cp['B94_center4_from_native16_Y'])/rms(cy)-1)<1e-7,'B94_level_contract')
        full.append(row_scores(x,pred));center.append(row_scores(x[CENTER],cp))
        check()
        if i+1 in (8,16,24,32,38):print('B107 processed fixed observations:',i+1,flush=True)
    req(len(full)==len(center)==done==38,'incomplete_panel')
    check()
    stage('aggregation')
    payload=dict(study='B107 retrospective physical AMI, frozen B94, not a fresh cohort',base_commit=BASE,source_sha256=source_hashes,public_estimator_sha256={'B94':B94_SHA,'V1':V1_SHA,'denoiser':CK_SHA},protocol='one native enhance_batch float forward per full 16 s input; no true scale in inference',started_from_preapproved_private_lock=True,system=dict(python=platform.python_version(),libraries=observed_versions,device='CPU single thread'),counts=dict(windows=38,prior_unavailable=2,teams=5,prior_verified_people=20,fixed_sites=3,site_window_counts_sorted=sorted(Counter(s).values()),native_full_forward_calls=done),full16_primary=aggregate(full,g,s),center4_secondary=aggregate(center,g,s),zero_or_nonfinite=0,no_training=True,no_audio_output=True)
    check()
    payload['elapsed_seconds']=time.perf_counter()-start
    # Exclusive, never overwrite; allow_nan=False. No per-case or privately linked data in payload.
    encoded=json.dumps(payload,ensure_ascii=True,indent=2,allow_nan=False)+'\n'
    tmp=out.with_suffix('.incomplete_private.json')
    with tmp.open('x',encoding='utf-8',newline='\n') as f:f.write(encoded);f.flush();os.fsync(f.fileno())
    check()
    # Windows rename is exclusive when destination exists. Keep a failed temporary receipt private.
    req(not out.exists(),'exclusive_new_output_only')
    os.rename(tmp,out)
    stage('output_committed')
    print('B107 complete: aggregate only, n=38.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-lock',required=True);parser.add_argument('--lock-sha256',required=True)
    parser.add_argument('--out',required=True);parser.add_argument('--authorize-local-physical-numeric-only',action='store_true')
    parser.add_argument('--supervisor-pid',required=True,type=int)
    args=parser.parse_args()
    def cutoff():
        print('B107_FAIL '+CURRENT_STAGE+' TimeoutError wall_time_budget_900s none',file=sys.stderr,flush=True);os._exit(124)
    timer=threading.Timer(900,cutoff);timer.daemon=True;timer.start()
    try:run(args)
    except Exception as exc:
        # Emit only an approved stage, exception class and bounded identifier. No raw traceback/path.
        known={'metric_shape_or_nonfinite','zero_waveform','undefined_centered_SI','zero_Y','undefined_positive_scalar_oracle_shape','zero_baseline_shape_denominator','scalar_shape_invariance','cluster_structure','overlay_root','overlay_manifest_digest','overlay_role','overlay_whitelist','overlay_reparse_or_external_path','overlay_extra_or_missing_files','overlay_extra_or_missing_dirs','overlay_file_digest','overlay_import_resolution'}
        name=type(exc).__name__
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,80}',name):name='Exception'
        code=str(exc) if isinstance(exc,Stop) or str(exc) in known else 'unclassified'
        if not re.fullmatch(r'[A-Za-z_0-9]{1,80}',code):code='unclassified'
        token=getattr(exc,'name',None)
        if not isinstance(token,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9.]{0,80}',token):token='none'
        print('B107_FAIL '+CURRENT_STAGE+' '+name+' '+code+' '+token,file=sys.stderr,flush=True)
        sys.exit(1)
    finally:timer.cancel()
