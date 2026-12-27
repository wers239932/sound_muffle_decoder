# B27 warm matched continuation code-only

Exact actual prep READY+readback pinned; actual dry/training separately root-authorized after static QA. No raw wave data, no CAL/DEV features indexed until single final. GPU exclusive, external process watchdog; dry≤180s, pair≤900s, eval≤300s. One exact training `run1`, no retry/resume/second path. B25b/B25c GPU priority. A complete then B, no selection of epochs.

```powershell
$root='<ISOLATED_RESEARCH_ROOT>'
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b27_fit_transient_training_native_r1\b27_train.py'
$prep=Join-Path $root 'b27_fit_transient_classifier_native\run1'
$out=Join-Path $root 'b27_fit_transient_training_native_r1\run1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8';$env:OMP_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
# Fresh GPU process; don't inherit CUDA_VISIBLE_DEVICES=-1 from prep.
& $py -X utf8 -B $code dry --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA
& $py -X utf8 -B $code train-A --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA
& $py -X utf8 -B $code train-B --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA
& $py -X utf8 -B $code eval --out $out --prep-run $prep --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA --approved-A-sha $A1000_SHA --approved-B-sha $B1000_SHA
```

Final exit2 NO_GO (incl CAL absent); prepare only sanitized aggregate/report for release, private model/arrays/rows stay project-only. Original B17-B remains if no usable matched gain. No independent real claim, no hidden source/leaf truth. No rerun or alternate after STOP/START incomplete.