"""Independent wall-clock/RAM/concurrency guard for one exact B107 child.

No media, model, numpy or torch access here; do not terminate another process.
The lock and receipt are local/private. Output from the child is sanitized.
"""
import argparse,json,os,re,subprocess,sys,threading,time
from pathlib import Path
from run_b107 import file_hash,jread,no_other_python,available_ram,BASE,PREVIOUS_LOCK_SHA,V2_LOCK_SHA,V2_STOP_SHA,STAGES
from dependency_overlay import verify_overlay

HERE=Path(__file__).resolve().parent
LIMIT=900.
RAM=4*2**30
POLL=.5

def child_working_set(process):
    # Own child handle only, no unrelated process inspection.
    import ctypes as C
    from ctypes import wintypes as W
    class Mem(C.Structure):
        _fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(k,C.c_size_t) for k in ('peak','current','quota_peak_paged','quota_paged','quota_peak_nonpaged','quota_nonpaged','pagefile','peak_pagefile')]
    m=Mem();m.cb=C.sizeof(m)
    fn=C.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
    fn.argtypes=[W.HANDLE,C.POINTER(Mem),W.DWORD];fn.restype=W.BOOL
    if fn(W.HANDLE(int(process._handle)),C.byref(m),C.sizeof(m)):return int(m.peak)
    return None

def req(ok,code):
    if not ok:raise ValueError(code)

def supervise(args):
    req(sys.platform=='win32' and sys.version_info[:2]==(3,11),'platform_or_python')
    req(args.authorize_local_physical_numeric_only,'missing_explicit_permit')
    lock_path=Path(args.private_lock).resolve(strict=True)
    req(file_hash(lock_path)==args.lock_sha256,'unexpected_lock')
    lock=jread(lock_path)
    req(lock['base_commit']==BASE and lock['role']=='RETROSPECTIVE_LOCKED_38_NO_FIT_NO_REPLACEMENT','wrong_lock_role')
    req(lock['previous_lock_sha']==PREVIOUS_LOCK_SHA and file_hash(lock_path.parent/'run_lock_private.json')==PREVIOUS_LOCK_SHA,'original_lock_provenance')
    req(lock['v2_lock_sha']==V2_LOCK_SHA and file_hash(lock_path.parent/'run_lock_v2_private.json')==V2_LOCK_SHA and lock['v2_stop_sha']==V2_STOP_SHA and file_hash(lock_path.parent/'supervisor_receipt_private.json')==V2_STOP_SHA,'v2_STOP_provenance')
    former=jread(lock_path.parent/'run_lock_v2_private.json')
    req(all(file_hash(lock_path.parent/'v2_source_snapshot_private'/k)==v for k,v in former['source_hashes'].items()),'v2_source_provenance')
    src={p:file_hash(HERE/p) for p in ('B107_PRE.md','metrics.py','run_b107.py','supervise_b107.py','dependency_overlay.py')}
    req(src==lock['source_hashes'],'source_digest')
    verify_overlay(lock_path.parent,lock['overlay_manifest_sha'])
    out=Path(args.out).resolve();receipt=lock_path.parent/'supervisor_receipt_v3_private.json'
    req(out.parent==lock_path.parent and out.name=='B107_AGGREGATES_v3.json' and not out.exists() and not out.with_suffix('.incomplete_private.json').exists() and not receipt.exists(),'output_already_exists_or_not_private_location')
    start=time.monotonic();p=None;code=None;reason='unknown';peak=None;min_ram=None
    captured={'stdout':[],'stderr':[]};omitted={'stdout':0,'stderr':0};threads=[]
    def consume(stream,which):
        for line in stream:
            line=line.strip()
            ok=(line.startswith('B107_STAGE ') and line[11:] in STAGES) or re.fullmatch(r'B107 processed fixed observations: (8|16|24|32|38)',line) or line=='B107 complete: aggregate only, n=38.'
            fail=re.fullmatch(r'B107_FAIL (?:'+'|'.join(STAGES)+r') [A-Za-z_][A-Za-z_0-9]{0,80} [A-Za-z_0-9]{1,80} [A-Za-z_][A-Za-z_0-9.]{0,80}',line)
            if (ok or fail) and len(captured[which])<100:
                captured[which].append(line);print(line,flush=True)
            else:omitted[which]+=1
    def inspect(allowed=()):
        nonlocal min_ram
        free=available_ram();min_ram=free if min_ram is None else min(free,min_ram)
        if free<RAM:return 'less_than_4_GiB_available'
        if not no_other_python(allowed):return 'concurrent_local_compute'
        return None
    try:
        reason=inspect()
        if reason is None:
            command=[sys.executable,'-I','-B',str(HERE/'run_b107.py'),'--private-lock',str(lock_path),'--lock-sha256',args.lock_sha256,'--out',str(out),'--authorize-local-physical-numeric-only','--supervisor-pid',str(os.getpid())]
            p=subprocess.Popen(command,cwd=HERE.parent,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace')
            threads=[threading.Thread(target=consume,args=(p.stdout,'stdout'),daemon=True),threading.Thread(target=consume,args=(p.stderr,'stderr'),daemon=True)]
            for t in threads:t.start()
            while True:
                if time.monotonic()-start>=LIMIT:
                    reason='wall_time_budget_900s';break
                try:
                    reason=inspect((p.pid,))
                    q=child_working_set(p)
                    if q is not None:peak=q if peak is None else max(peak,q)
                except Exception:
                    reason='supervisor_resource_inventory_error';break
                if reason is not None:break
                code=p.poll()
                if code is not None:
                    reason='complete' if code==0 and out.is_file() else 'child_error_or_incomplete';break
                time.sleep(min(POLL,max(0.,LIMIT-(time.monotonic()-start))))
    except Exception:
        reason='own_supervisor_exception'
    finally:
        if p is not None and p.poll() is None:
            # Never touch any process except our own Popen child handle.
            p.terminate()
            try:p.wait(timeout=5.)
            except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5.)
        if p is not None:code=p.poll()
        for t in threads:t.join(timeout=1.)
        summary=dict(supervisor_status=reason,child_exit_code=code,wall_seconds=time.monotonic()-start,configured_limit_seconds=LIMIT,poll_seconds=POLL,minimum_available_RAM_MiB=None if min_ram is None else min_ram/2**20,peak_child_working_set_MiB=None if peak is None else peak/2**20,plan_sha256=src,overlay_manifest_sha256=lock['overlay_manifest_sha'],aggregate_exists=out.is_file(),other_processes_terminated=0,sanitized_child_stages=captured,omitted_child_line_counts=omitted)
        with receipt.open('x',encoding='utf-8',newline='\n') as f: json.dump(summary,f,indent=2,allow_nan=False);f.write('\n')
        print('B107 supervisor outcome:',reason,'child_exit',code,flush=True)
    return 0 if reason=='complete' else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-lock',required=True);parser.add_argument('--lock-sha256',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--authorize-local-physical-numeric-only',action='store_true')
    try:sys.exit(supervise(parser.parse_args()))
    except Exception as exc:
        print('B107 supervisor refused:',type(exc).__name__,file=sys.stderr,flush=True);sys.exit(1)
