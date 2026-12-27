# B25b one exact native run — code-only

Three separate root approvals. Exact `run1` only, no retry/second directory, no source replacement after frozen roster. Plan metadata only; prequal reads canonical TRAIN physical descriptors/new synthetic TRAIN wave, **no stock D/model/VAL**; prep stock D on frozen feasible roster only, same fallback. No optimizer. CPU exclusive resource gate and external persistent supervisor for each stage; prequal300s, combined physical+stock D prep600s. Private bank and per-row descriptors local only. Source/metadata pin paths hardcoded to authorized G5; no transfer.

```powershell
$root='<ISOLATED_RESEARCH_ROOT>'
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b25b_target_active_native\b25b_prep.py'
$out=Join-Path $root 'b25b_target_active_native\run1'
$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
& $py -X utf8 -B $code plan --out $out
& $py -X utf8 -B $code prequal --out $out --approved-plan-sha $PLAN_READY_SHA
# Check full ROSTER_READY SHA and independent physical-pool/assigned-slot/coverage QA before D.
& $py -X utf8 -B $code prep --out $out --approved-plan-sha $PLAN_READY_SHA --approved-roster-sha $ROSTER_READY_SHA
```

Exit2 physical/roster/post-D NO_GO means close this family, no replacement/relaxation. Any STOP or incomplete START no restart. Independent full append QA and root separate trainer approval only if PREP_READY. New trainer horizon timing-only1200/2400/4000 pair≤45min, no actual train code here. No independent new recording claims, no E6/VAL/confirm, no publication of source identities/audio.