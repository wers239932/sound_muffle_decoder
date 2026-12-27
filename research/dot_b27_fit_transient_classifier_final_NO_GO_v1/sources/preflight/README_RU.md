# B27 one exact G5 run — prospective FIT-only feature prep

No trainer/model in package. Separate root approvals for metadata plan, actual pure physical FIT962 prequal/new procedural TRAIN waves, and actual D/logmel prep after immutable roster. No B25/B25b append or CAL/DEV/E6 raw waveform indexing, no external transfer. Whole canonical data SHA integrity only; only FIT indexes physically decoded. Read-only previous features. Exact one run1; no retry/second path, no replacement after locked roster. CPU-only prequal≤300s, combined prequal+D prep≤600s; external watchdog, no concurrent heavy process. B25b GPU priority.

```powershell
$root='<ISOLATED_RESEARCH_ROOT>'
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b27_fit_transient_classifier_native\b27_prep.py'
$out=Join-Path $root 'b27_fit_transient_classifier_native\run1'
$env:CUDA_VISIBLE_DEVICES='-1';$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
& $py -X utf8 -B $code plan --out $out
& $py -X utf8 -B $code prequal --out $out --approved-plan-sha $PLAN_READY_SHA
# Independent exact FIT role/physical roster/coverage QA, root approval before D.
& $py -X utf8 -B $code prep --out $out --approved-plan-sha $PLAN_READY_SHA --approved-roster-sha $ROSTER_READY_SHA
```

Actual PREP_READY plus independent bank/readback/role QA and root separate trainer lock required. Invalid bank zeros never input, use exact designated old B17 row/slot feature, fine mask -100 in designated slots on both arms. Final no production/independent real claim, no model-ready/optimizer until actual gate. Exit2 NO_GO or persistent STOP, no retries/retuning/replacement. Private source IDs, recipes and receipt/feature arrays stay G5.