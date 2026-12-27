# B23 direct native launch contract

Code only; no model/data read during authoring. Actual run only after independent QA and separate root approvals, B19b/B22 restoration priority. Fresh direct child `run1`, stage STARTED and STOP immutable, no retry/resume. External supervisor logs exact args/code SHA/resource/UTC and persistent result; stop own process on timeout, do not launch concurrent GPU. Plan feature-only (no waveform), dry ~120s cap, train1050s/arm, eval300s. No new dependencies/downloads.

```powershell
$root=$env:DOT_RESEARCH_ROOT
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b23_denselast_native\b23.py'
$out=Join-Path $root 'b23_denselast_native\run1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $py -X utf8 -B $code plan --out $out
& $py -X utf8 -B $code dry --out $out --approved-plan-sha $PLAN_READY_SHA
& $py -X utf8 -B $code train-A --out $out --approved-plan-sha $PLAN_READY_SHA --approved-dry-sha $DRY_READY_SHA
# Root check CONTROL_REPRO_READY and TRAIN_COMPLETE exact before B.
& $py -X utf8 -B $code train-B --out $out --approved-plan-sha $PLAN_READY_SHA --approved-dry-sha $DRY_READY_SHA
& $py -X utf8 -B $code eval --out $out --approved-plan-sha $PLAN_READY_SHA --approved-dry-sha $DRY_READY_SHA --approved-A-sha $A2000_SHA --approved-B-sha $B2000_SHA
```

Use exact PLAN_READY.json and DRY_READY.json full SHA. Exit2 final scientific NO_GO (including CAL absence); other failures engineering STOP, preserve evidence. Private raw feature bank/row identities/logits/checkpoints remain project-only; release sanitized aggregate/code/receipt after independent approval, no data or audio. No new source claim, no production pass.
