#!/usr/bin/env python3
"""Tiny source-only extensibility dry run. No data, audio files, D or model access.
Usage: python on_demand_dry.py --generator ../dot_data_proc_environment_v1/generator.py --v1-manifest ../dot_data_proc_environment_v1/SOURCE_MANIFEST.json --output NEW.json
"""
import argparse,importlib.util,hashlib,json,time
from pathlib import Path
import numpy as np
GEN_SHA='337bc103fa26eb940957051f168e9f257348399e3c5aaee5cbbfd0ad7f8faeee'
V1_MANIFEST_SHA='e31320330cad2ed7f01cab067c3e1f97040564b57692fb5a2ebf951e23881ff8'
EXP_PREFIX=28061228
FAMILIES=('contact','steps','rolling','friction','air','water')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def open_generator(path):
 if sha(path)!=GEN_SHA: raise ValueError('generator hash mismatch')
 spec=importlib.util.spec_from_file_location('proc_v1_separate_worker',path)
 mod=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(mod)
 # Isolated module instance, strictly source-only expansion worker. Does not
 # mutate v1 files or diagnostic namespace, nor import any training code.
 assert mod.SEED=={'train':28061227,'synthetic_diag':28161227}
 mod.SEED['train']=EXP_PREFIX
 return mod
def group_index(family,ordinal):
 # Alternate trait band within every family, not a parity-locked family mapping.
 if family not in FAMILIES or not isinstance(ordinal,int) or not 0<=ordinal<2048: raise ValueError('invalid expansion address')
 f=FAMILIES.index(family)
 return 12*(ordinal//2)+2*f+ordinal%2
def group(mod,family,ordinal):
 i=group_index(family,ordinal)
 g=mod.group('train',i,family)
 g['group_id']=f'PROCEXP-v1/train/{family}/{ordinal:04d}'
 assert g['seed_prefix']==EXP_PREFIX and g['trait_band']==ordinal%2
 return g
def render(mod,family,ordinal,variant):
 if variant not in range(4): raise ValueError('invalid expansion variant')
 g=group(mod,family,ordinal)
 y,m=mod.render(g,variant)
 assert y.shape==(64000,) and y.dtype==np.dtype('<f4') and np.isfinite(y).all()
 assert m['group_id']==g['group_id'] and m['variant']==variant
 assert (0.08<=g['trait_u']<=0.32 or .68<=g['trait_u']<=.92)
 assert (.12<=g['rt60_s']<=.30 or .60<=g['rt60_s']<=.90)
 return y,g,m
def main():
 p=argparse.ArgumentParser();p.add_argument('--generator',type=Path,required=True);p.add_argument('--v1-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 assert sha(a.v1_manifest)==V1_MANIFEST_SHA
 q=json.loads(a.v1_manifest.read_text())
 old_wave={r['wave_sha256'] for r in q['clips']};old_pcm={r['pcm16_sha256'] for r in q['clips']};old_group={g['group_id'] for g in q['groups']}
 assert len(old_wave)==len(old_pcm)==304 and len(old_group)==152
 # Mathematical address test only: neither these group parameters nor their waves
 # are generated. At most 2,048 active groups may be registered in a future run.
 addresses={group_index(f,i) for f in FAMILIES for i in range(2048)}
 assert len(addresses)==6*2048 and all(group_index(f,i)%2==i%2 for f in FAMILIES for i in (0,1,2046,2047))
 x=open_generator(a.generator);z=open_generator(a.generator)
 t=time.perf_counter();rows=[];ids=set();times=[];groups=[]
 for f,k in zip(FAMILIES,(0,1,0,1,0,1)):
  for v in range(4):
   t0=time.perf_counter();y,g,m=render(x,f,k,v);times.append(time.perf_counter()-t0)
   yr,gr,mr=render(z,f,k,v)
   assert np.array_equal(y,yr) and g==gr and m==mr
   assert m['wave_sha256'] not in old_wave and m['pcm16_sha256'] not in old_pcm and g['group_id'] not in old_group
   ids.add(g['group_id'])
   rows.append(m)
   if v==0:groups.append(g)
 assert len(ids)==6 and len(rows)==len({r['wave_sha256'] for r in rows})==len({r['pcm16_sha256'] for r in rows})==24
 # No new diagnostic generation or comparison to actual real data.
 out=dict(schema='proc_expansion_source_only_dry_v1',generator_sha256=GEN_SHA,v1_manifest_sha256=V1_MANIFEST_SHA,expansion_seed_prefix=EXP_PREFIX,address_space_integer_test=len(addresses),actual_groups=len(ids),actual_clips=len(rows),deterministic_exact_repeats=len(rows),wave_sha_unique_new=len({r['wave_sha256'] for r in rows}),pcm16_sha_unique_new=len({r['pcm16_sha256'] for r in rows}),exact_hash_overlap_with_v1=0,diagnostic_namespace_untouched=True,trait_bands={0:sum(g['trait_band']==0 for g in groups),1:sum(g['trait_band']==1 for g in groups)},min_rms=min(m['rms'] for m in rows),max_peak=max(m['peak'] for m in rows),source_deletion_error_max=max(m['paired_deletion_component0_residual_max_abs'] for m in rows),events=sum(m['event_count'] for m in rows),single_render_sec_median=float(np.median(times)),all_render_and_rerender_seconds=time.perf_counter()-t,actual_audio_files_written=0,model_updates=0,real_validation=0,near_duplicate_checks_new=False,notes='24 deterministic source dry renders only, not full 2048-group bank or G5 runtime. Exact waveform/PCM comparison only; future extension needs near-duplicate and mixture preflight.')
 a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
 print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
