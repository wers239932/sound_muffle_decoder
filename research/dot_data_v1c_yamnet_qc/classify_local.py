"""Offline flags only, requires already acquired authorized originals and QC receipts."""
import argparse, collections, csv, hashlib, importlib.metadata, json, pathlib, platform, time, wave
import numpy as np
import scipy
from scipy.signal import resample_poly
from ai_edge_litert.interpreter import Interpreter

def sha(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha(p.read_bytes())
def write_json(p,j): p.write_text(json.dumps(j,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def main():
 a=argparse.ArgumentParser(); a.add_argument('--input-dir',type=pathlib.Path,required=True);a.add_argument('--rule',type=pathlib.Path,required=True);a.add_argument('--model',type=pathlib.Path,required=True);a.add_argument('--labels',type=pathlib.Path,required=True);a.add_argument('--out',type=pathlib.Path,required=True);args=a.parse_args()
 assert not args.out.exists();args.out.mkdir(mode=0o700)
 rule=json.loads(args.rule.read_text()); assert sha_file(args.model)==rule['model_sha256'] and sha_file(args.labels)==rule['label_sha256']
 labels=args.labels.read_text().splitlines();assert len(labels)==521
 def ids(m):
  result=[int(k) for k in m];assert all(labels[i]==m[str(i)] for i in result);return np.array(result,dtype=np.int32)
 target_ids={k:ids(v) for k,v in rule['target_classes'].items()}; group_ids={k:ids(v) for k,v in rule['groups'].items()}
 thr=rule['thresholds']; sr=rule['windows']['sr']; size=rule['windows']['samples'];hop=rule['windows']['hop']
 qc_path=args.input_dir/'qc_final_34_stop/PRIVATE_qc_rows.json'; qc=json.loads(qc_path.read_text()); inv_path=args.input_dir/'PRIVATE_cumulative_inventory.json';inv=json.loads(inv_path.read_text())
 acquired={r['id']:r for r in inv if r['status'].startswith('ACQUIRED_')}; qmap={r['id']:r for r in qc}; paths=list(args.input_dir.glob('acquired_block*/*.wav')); wavs={p.stem:p for p in paths}
 assert len(acquired)==len(qmap)==len(paths)==len(wavs)==34 and acquired.keys()==qmap.keys()==wavs.keys()
 t0=time.perf_counter(); i=Interpreter(model_path=str(args.model),num_threads=1);i.allocate_tensors();inp=i.get_input_details()[0];out=i.get_output_details()[0];assert inp['shape'].tolist()==[size] and inp['dtype']==np.float32 and out['shape'].tolist()==[1,521] and out['dtype']==np.float32
 def pred(w):
  i.set_tensor(inp['index'],np.ascontiguousarray(w,dtype=np.float32));i.invoke(); x=i.get_tensor(out['index'])[0].copy(); assert x.shape==(521,) and np.isfinite(x).all() and (x>=0).all() and (x<=1.000001).all();return x
 # Silence and deterministic impulses smoke sanity; scores need not be a correct perceptual label.
 z=pred(np.zeros(size,np.float32));rep=pred(np.zeros(size,np.float32));assert np.array_equal(z,rep)
 pulse=np.zeros(size,np.float32);pulse[::2400]=.1;pr=pred(pulse);assert not np.array_equal(z,pr)
 smoke_seconds=time.perf_counter()-t0;t0=time.perf_counter(); details=[]; win_total=0
 generic=set(range(494,521))
 n_audio=0
 for id_,r in sorted(qmap.items()):
  p=wavs[id_]; ar=acquired[id_]; assert r['license']==ar['license']=='CC0-1.0' and r['source_technical_ok'] and not r['near_duplicate_flag'] and r['split']==ar['split'] and r['family']==ar['family']
  assert sha_file(p)==r['raw_wav_sha256'];
  with wave.open(str(p),'rb') as w:
   assert w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==44100 and w.getcomptype()=='NONE';raw=w.readframes(w.getnframes()); assert len(raw)==w.getnframes()*2
  assert sha(raw)==r['pcm_sha256']; x=resample_poly(np.frombuffer(raw,dtype='<i2').astype(np.float64)/32768,160,441).astype(np.float32); clamp=int(np.sum(np.abs(x)>1));np.clip(x,-1,1,out=x); assert len(x)>=6*sr and np.isfinite(x).all()
  starts=list(range(0,len(x)-size+1,hop));last=len(x)-size
  if starts[-1]!=last:starts.append(last)
  scores=np.stack([pred(x[j:j+size]) for j in starts]);win_total+=len(starts); n_audio+=len(x); ranks=np.argsort(-scores,axis=1,kind='stable')[:,:5]; tops=np.take_along_axis(scores,ranks,axis=1)
  group_flags={}
  for k,ind in group_ids.items():
   s=scores[:,ind];maxs=s.max(axis=1);classmax=ind[s.argmax(axis=1)]; idx=int(maxs.argmax()); test=(maxs>=thr['group_any'])|np.any(np.isin(ranks[:,:3],ind)&(tops[:,:3]>=thr['group_top3_floor']),axis=1)
   strongest=bool(np.any(maxs>=thr['strong_any']) or np.sum(maxs>=thr['strong_twice'])>=2)
   group_flags[k]={'flag':bool(test.any()),'strong_review_priority':strongest,'flagged_windows':int(test.sum()),'max_score':float(maxs[idx]),'max_category':labels[int(classmax[idx])],'max_window_start_s':starts[idx]/sr,'flagged_peak_category_intervals':[{'start_s':starts[j]/sr,'end_s':(starts[j]+size)/sr,'category':labels[int(classmax[j])],'score':float(maxs[j])} for j in np.flatnonzero(test)]}
  ind=target_ids[r['target']]; exp_scores=scores[:,ind].max(axis=1); support=(exp_scores>=thr['target_any'])|np.any(np.isin(ranks,ind)&(tops>=thr['target_top5_floor']),axis=1)
  expmaxidx=int(exp_scores.argmax()); expcls=int(ind[scores[expmaxidx,ind].argmax()]); target_not_supported=not bool(support.any())
  unrelated=np.array([(int(t) not in generic and t not in ind and float(v)>=thr['unrelated_dominance'] and not bool(support[j])) for j,(t,v) in enumerate(zip(ranks[:,0],tops[:,0]))]);ap=r['earliest_passing_crop']; ap_support={}
  if ap:
   for event in ('prior','target'):
    lo=ap['crop_start_s']+ap[event+'_start_s'];center=lo+.064; overlapping=[j for j,s in enumerate(starts) if s/sr<=center<(s+size)/sr]; assert overlapping
    ap_support[event]={'raw_proxy_start_s':lo,'raw_proxy_end_s':lo+.128,'target_support_any':bool(support[overlapping].any()),'max_target_score':float(exp_scores[overlapping].max()),'argmax_window_start_s':starts[overlapping[int(exp_scores[overlapping].argmax())]]/sr}
  flags=[k for k,v in group_flags.items() if v['flag']]
  hold=bool(set(flags)&{'music_or_singing','instrument_including_bells','broadcast','speech_or_spoken_voice'})
  details.append({'id_private':id_,'raw_wav_sha256':r['raw_wav_sha256'],'pcm_sha256':r['pcm_sha256'],'split':r['split'],'family':r['family'],'target_metadata':r['target'],'legacy_creator_overlap':r['legacy_creator_overlap'],'foley':bool(r['foley']),'raw_aperture_proxy_pass':r['raw_aperture_proxy_pass'],'source_technical_ok':r['source_technical_ok'],'duration_s':r['duration_s'],'resample_clamped_samples':clamp,'window_count':len(starts),'group_flags':group_flags,'target_not_supported_review':target_not_supported,'target_support_windows':int(support.sum()),'target_max_score':float(exp_scores[expmaxidx]),'target_max_category':labels[expcls],'target_max_window_start_s':starts[expmaxidx]/sr,'dominant_unrelated_review':bool(unrelated.any()),'dominant_unrelated_windows':int(unrelated.sum()),'aperture_review':ap_support,'aperture_support_missing_review':bool(ap and not all(v['target_support_any'] for v in ap_support.values())),'speech_music_instrument_broadcast_review_hold':hold,'semantic_status':'NOT_ANNOTATED; no train/cal/confirm until independently reviewed','window_top5':[{'start_s':starts[j]/sr,'end_s':(starts[j]+size)/sr,'top5':[{'category':labels[int(c)],'score':float(v)} for c,v in zip(ranks[j],tops[j])],'target_support':bool(support[j])} for j in range(len(starts))]})
 elapsed=time.perf_counter()-t0
 write_json(args.out/'PRIVATE_flags.json',details)
 # Annotation form intentionally blank; classifier windows are cues only, not semantic labels.
 with (args.out/'PRIVATE_human_review.csv').open('w',newline='',encoding='utf-8') as f:
  fields=['id_private','raw_wav_sha256','split','family','target_metadata','legacy_creator_overlap','foley','raw_aperture_proxy_pass','duration_s','prior_energy_proxy_start_s','target_energy_proxy_start_s','model_review_flags','music_or_speech_or_instrument_review_hold','reviewer','music_present','speech_present','instrument_present','natural_event_confirmed','same_event_type_prior_target','prior_onset_s','prior_offset_s','target_onset_s','target_offset_s','other_sources_or_Foley','confidence','decision','notes']
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for d in details:
   w.writerow({**{k:d[k] for k in fields if k in d},'prior_energy_proxy_start_s':d['aperture_review'].get('prior',{}).get('raw_proxy_start_s',''),'target_energy_proxy_start_s':d['aperture_review'].get('target',{}).get('raw_proxy_start_s',''),'model_review_flags':';'.join([k for k,v in d['group_flags'].items() if v['flag']]+[k for k in ('target_not_supported_review','dominant_unrelated_review','aperture_support_missing_review') if d[k]]),'music_or_speech_or_instrument_review_hold':d['speech_music_instrument_broadcast_review_hold']})
 def agg(ds):
  return {'count':len(ds),'windows':sum(d['window_count'] for d in ds),'group_flag_counts':{k:sum(d['group_flags'][k]['flag'] for d in ds) for k in group_ids}, 'group_strong_priority_counts':{k:sum(d['group_flags'][k]['strong_review_priority'] for d in ds) for k in group_ids},'speech_music_instrument_broadcast_review_holds':sum(d['speech_music_instrument_broadcast_review_hold'] for d in ds),'target_not_supported_reviews':sum(d['target_not_supported_review'] for d in ds),'dominant_unrelated_reviews':sum(d['dominant_unrelated_review'] for d in ds),'raw_aperture_proxy_passes':sum(d['raw_aperture_proxy_pass'] for d in ds),'aperture_support_missing_reviews':sum(d['aperture_support_missing_review'] for d in ds),'any_classifier_review_flags':sum(any(v['flag'] for v in d['group_flags'].values()) or d['target_not_supported_review'] or d['dominant_unrelated_review'] or d['aperture_support_missing_review'] for d in ds),'resample_clamped_samples_total':sum(d['resample_clamped_samples'] for d in ds),'human_semantically_confirmed':0,'ready_for_model_panel':0}
 eligible=[d for d in details if not d['legacy_creator_overlap'] and not d['foley'] and d['raw_aperture_proxy_pass']];assert len(eligible)==24
 # Model output aggregate only, no IDs, names, source hashes or exact times publicly.
 import sys
 receipt={'schema':'fsd_yamnet_offline_review_v1','rule_sha256':sha_file(args.rule),'model_sha256':sha_file(args.model),'label_sha256':sha_file(args.labels),'script_sha256':sha_file(pathlib.Path(__file__)),'model_url':rule['model_url'],'model_card':rule['model_card'],'official_docs':rule['official_docs'],'model_license':'Apache-2.0','runtime':{'python':platform.python_version(),'machine':platform.machine(),'litert':importlib.metadata.version('ai-edge-litert'),'numpy':np.__version__,'scipy':scipy.__version__,'cpu_threads':1,'synthetic_smoke':'PASS finite/range/repeatability/nonconstant pulse vs silence','smoke_seconds':smoke_seconds,'whole_corpus_elapsed_s':elapsed,'total_inference_windows':win_total,'source_audio_duration_resampled_s':n_audio/sr,'real_time_factor':elapsed/(n_audio/sr),'input_shape':inp['shape'].tolist(),'output_shape':out['shape'].tolist()},'all_34':agg(details),'creator_distinct_27':agg([d for d in details if not d['legacy_creator_overlap']]),'creator_overlap_7':agg([d for d in details if d['legacy_creator_overlap']]),'creator_distinct_nonfoley_rawproxy_24':agg(eligible),'candidate_by_group':{f'{split}/{fam}':agg([d for d in eligible if d['split']==split and d['family']==fam]) for split in ('cal','confirm') for fam in ('repeat','impact')},'result':'Review queue only; no semantic proof, no score-based changes to split/roster, no automatically accepted or rejected data. Scores are uncalibrated, instrument and voice classes may be false positives. Every recording still requires human annotation before eligibility. No new audio GET or remote processing.'}
 write_json(args.out/'PUBLIC_aggregate.json',receipt)
 print(json.dumps(receipt,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
