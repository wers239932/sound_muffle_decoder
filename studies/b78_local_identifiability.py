"""B78 white-box local non-identifiability in the real-arithmetic discretized STFT model; no audio output."""
import time,json
import b78_continuous_nr as u
wb,dat,spl,old,f,b,t,np,P=u.wb,u.dat,u.spl,u.old,u.f,u.b,u.t,u.np,u.P
from torch.nn import functional as F
OUT=P/'b78_local_identifiability.json';NOTE=P/'NR_LOCAL_IDENTIFIABILITY_RU.md'
def binary(x,k):
 xx=wb.analysis(x,False);z=wb.db(xx);mu=z.mean(2,keepdim=True);sg=z.std(2,correction=0,keepdim=True);p=wb.db(wb.analysis(x));return (p>mu+k*sg),((p-mu)/sg.clamp_min(1e-15)),mu,sg
def sm(a):
 def tr(n):return (n+1-t.arange(-n,n+1,device=a.device).abs()).to(a.dtype)/(n+1.)**2
 q=F.conv2d(a[:,None],tr(8)[None,None,:,None],padding=(8,0));return F.conv2d(q,tr(6)[None,None,None,:],padding=(0,6))[:,0]
def cg(y,m):
 xx=y.clone();rr=y-wb.op(xx,m);p=rr.clone();r2=wb.dot(rr,rr);tol=1.e-26*wb.dot(y,y)
 for _ in range(70):
  ap=wb.op(p,m);aa=t.where(r2>tol,r2/wb.dot(p,ap).clamp_min(1e-270),0.);xx=xx+aa*p;rr=rr-aa*ap;rnew=wb.dot(rr,rr);p=rr+t.where(r2>tol,rnew/r2.clamp_min(1e-270),0.)*p;r2=rnew
 return xx
def arr(a):return a.detach().cpu().numpy()
@t.inference_mode()
def study():
 assert not OUT.exists() and not NOTE.exists();tm=time.perf_counter();r=spl.route();used_s=set();used_n=set();used_a=set();picked=[];rg=np.random.default_rng(781301)
 for jf,fold in enumerate(r['folds']):
  cc=0
  for pos in rg.permutation(fold['OOF']):
   id0=r['source_indices'][pos];md=f.parts['fit'][id0]
   if not md['source'] or md['source'] in used_n or md['creator'] in used_a or md['speaker'] in used_s:continue
   _,sx,nx=f.original('fit',id0)
   if np.max(abs(nx))<1.e-6:continue
   picked.append((sx+nx).astype('float64'));used_s.add(md['speaker']);used_n.add(md['source']);used_a.add(md['creator']);cc+=1
   if cc==4:break
 assert len(picked)==16;offs=[-.01,-.001,-.0001,-.00001,-.000001,-.0000001,.0000001,.000001,.00001,.0001,.001,.01];ba=[];co=[];marg=[];g0=[];kk=[];mr=[];vls=[]
 for start in range(0,len(picked),4):
  x=t.tensor(np.stack(picked[start:start+4]),device='cuda',dtype=t.float64);n=len(x);k=1.5;bb,z,mu,sd=binary(x,k);bo=sm(bb.double());ones=sm(t.ones_like(bo));p0=t.tensor([.60,.90,.60,.90],device='cuda',dtype=t.float64)[:,None,None]
  at=lambda p:ones+(bo-ones)*p
  M=at(p0);y=wb.op(x,M);ref=cg(y,M);g0+=wb.rel(ref,x).tolist();keep=sd.expand_as(z)>1e-13;lo=z.masked_fill(bb|~keep,-t.inf).amax((1,2));hi=z.masked_fill(~bb|~keep,t.inf).amin((1,2));mr+=arr((hi-lo)).tolist();marg+=arr(t.minimum(hi-k,k-lo)).tolist()
  for off in offs:
   m=at(p0+off);xo=cg(y,m);bb1,_,_,_=binary(xo,k);hit=(bb1!=bb).sum((1,2));re=wb.op(xo,sm(bb1.double())*(p0+off)+ones*(1-p0-off));trueerr=wb.rel(re,y);diff=wb.rel(xo,x)
   for i,a in enumerate(arr(hit)):
    vls.append(dict(case=start+i,p0=float(p0[i,0,0]),p_shift=off,binary_decisions_changed=int(a),new_input_RMS_distinct_fraction=float(diff[i]),forward_relative_error=float(trueerr[i])))
 sames=[a for a in vls if a['binary_decisions_changed']==0];assert sames and max(a['forward_relative_error'] for a in sames)<2e-11
 largest=[max([abs(a['p_shift']) for a in sames if a['case']==j],default=0.) for j in range(16)];diff=[max([a['new_input_RMS_distinct_fraction'] for a in sames if a['case']==j],default=0.) for j in range(16)]
 q=dict(task='Local numerical demonstration in float64 real-arithmetic stationary NR model; NOT native exact byte collision. Inputs only real recorded TRAIN scenes; no audio exported.',n_independent_recorded_sources=16,true_p_values=[.60,.90],threshold_k=k,changes=offs,strict_margin_all_cases=bool(min(marg)>0),min_abs_zdistance_to_threshold=float(min(marg)),within_case_k_interval_width_median=float(np.median(mr)),k_width_range=[float(min(mr)),float(max(mr))],number_tested_nonzero_shifts=n*4*len(offs),number_same_branch_different_input=len(sames),cases_with_at_least_one_such_example=len({v['case'] for v in sames}),largest_TESTED_unchanged_branch_shift_per_case_median=float(np.median(largest)),largest_TESTED_unchanged_branch_shift_overall=float(max(largest)),distinct_wave_RMS_fraction_at_largest_successful_shift_per_case_median=float(np.median(diff)),largest_distinct_wave_RMS_fraction=float(max(diff)),max_repeat_forward_relative_error_when_same_branch=max(a['forward_relative_error'] for a in sames),nominal_inverse_relative_error_max=max(g0),details=vls,elapsed_seconds=time.perf_counter()-tm,GPU=t.cuda.get_device_name(0))
 f.save(OUT,q)
 text=f"""# Почему название NoiseReduce не определяет единственную исходную смесь
Рассматривается дискретный STFT-алгоритм стационарной ветки в вещественной арифметике. Это не утверждение о побитовом равенстве в нативном float32 файле и не криптография.

Пусть A — оконный анализ STFT с правильным дополнением нулями, а обратное перекрывающееся суммирование нормировано на сумму квадратов окон. При фиксированных бинарных решениях B исходное усиление есть 1−p+pB, после — его свёртка с положительным ядром. При 0<p<1 маска строго положительна, в том числе на частотных краях: хотя там коэффициент может быть ниже 1−p, он не равен нулю. На центральном временном интервале Hann из локальной конфигурации имеет постоянную положительную сумму квадратов; синтез здесь — соответствующий масштабированный сопряжённый анализ с обрезкой. Поэтому линейный оператор L(B,p) положительно определён и обратим. Это свойство всей операции STFT→маска→overlap-add, не формула деления STFT(Y) на маску.

Если у конечного числа исходных TF-тестов есть положительный зазор до порога, малое изменение смеси не меняет B: логарифм с конечным eps, max, среднее и стандартное отклонение непрерывны. Для истинной пары p₀,x₀ положим Y=L(B,p₀)x₀ и для соседних p определим x(p)=L(B,p)⁻¹Y. Непрерывность обратной матрицы означает, что достаточно близкие x(p) сохраняют все те же решения B и потому дают тот же Y. Если изменение оператора действует на x₀ нетривиально, это разные входные смеси. Так что даже **внутри** 0<p<1 без априорных знаний о допустимом сигнале сила и исходная смесь в общем случае локально не определяются однозначно. При фиксированном x диапазон k между соседними значениями стандартизированных коэффициентов может давать идентичные бинарные решения даже без изменения смеси.

Проверка FP64 на {q['n_independent_recorded_sources']} разных реальных бытовых источниках и дикторах, p₀=0,60 или 0,90. Не нулевая особая настройка: {q['number_same_branch_different_input']} из {q['number_tested_nonzero_shifts']} проверенных ненулевых смещений сохранили все бинарные решения; хотя бы один пример получен у {q['cases_with_at_least_one_such_example']}/16. Наибольшая относительная ошибка повторного прямого оператора в этих примерах {q['max_repeat_forward_relative_error_when_same_branch']:.3g}. Медианная наибольшая проверенная неизменившая ветвь разница p — {q['largest_TESTED_unchanged_branch_shift_per_case_median']:.3g}; максимальное наблюдённое различие исходной смеси в этой узкой проверке {q['largest_distinct_wave_RMS_fraction']:.3g} от RMS. Поэтому эти данные подтверждают **условную локальную неоднозначность**, но не доказывают практически большой интервал. В противоположность этому B76 показал практически большую альтернативу, если семейство допускает нулевое подавление, и частичную статистическую идентифицируемость на выбранном распределении.

Нулевая точность на всей совокупности возможных сигналов и частая высокая точность на конкретном известном корпусе — разные утверждения. В этом контексте «неединственность» не исключает полезную статистическую оценку и калибровку её неопределённости.
"""
 NOTE.write_text(text,encoding='utf8');print({k:v for k,v in q.items() if k!='details'},flush=True)
if __name__=='__main__':study()
