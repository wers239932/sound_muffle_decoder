# B25b target-active restoration train/eval code-only

Actual exact PREP_READY plus independent bank/role/coverage QA and root approval before model. Same one direct `run1`; no retries/replacements/other run path. GPU exclusive, external START/STOP/time watchdog, exact paired milestone receipts. Dry180s including physical recheck, train pair<=45min or root lower documented deadline-only time, eval600s. Preserve actual source pool/append/rows/checkpoint data private G5. No new source/OOD/real confirmation.

```powershell
$root='<ISOLATED_RESEARCH_ROOT>'
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b25b_target_active_training_native\b25b_train.py'
$prep=Join-Path $root 'b25b_target_active_native\run1'
$out=Join-Path $root 'b25b_target_active_training_native\run1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8';$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
# Fresh GPU process, do NOT inherit CUDA_VISIBLE_DEVICES=-1 from CPU prep.
# $PAIR_SECONDS <=2700, actual deadline-only available time after delivery/eval/QA reserve; root explicit.
& $py -X utf8 -B $code dry --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --available-pair-seconds $PAIR_SECONDS
# Recompute deadline-only $LOCK_PAIR_SECONDS <= $PAIR_SECONDS before optimizer, no quality criterion.
& $py -X utf8 -B $code lock --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA --available-pair-seconds $LOCK_PAIR_SECONDS
# Common marks300,600,1200,2400,4000 only through locked 1200/2400/4000. Separate root approval each.
& $py -X utf8 -B $code train-pair --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA --approved-plan-sha $PLAN_SHA --stop 300
& $py -X utf8 -B $code eval --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA --approved-plan-sha $PLAN_SHA --approved-A-sha $A_FINAL_SHA --approved-B-sha $B_FINAL_SHA
```

Final evaluation only once after complete fixed pair and final SHA approval, includes frozen old viewed ordinary and new-role synthetic weak source screen; no DIAG wave before final. Exit2 scientific NO_GO (or exception STOP), no retune/retry. No E6 or actual independent source promotion.