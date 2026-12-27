# B19b native paired null – launch contract

Author code only. Each stage requires separate root authorization and actual exact READY digest. Run in a fresh direct child `run1` of this directory. No retry/resume; any STARTED or STOP means do not rerun. External supervisor should write a persistent START before subprocess and RESULT on exit/timeout with UTC, args, SHA; terminate only its own worker on timeout. Time cap prep600s, dry120s, train1800s per arm (driver + external process watchdog), final eval600s. No other GPU job. Set `$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'`, Python `-X utf8 -B`, inherited approved `.venv` only. No new dependencies.

```powershell
$root = $env:DOT_RESEARCH_ROOT
$py = Join-Path $root '.venv\Scripts\python.exe'
$code = Join-Path $root 'b19b_paired_null_native\b19b.py'
$out = Join-Path $root 'b19b_paired_null_native\run1'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
& $py -X utf8 -B $code plan --out $out
# Approve exact PLAN_READY.json hash, not printed PLAN.json hash.
& $py -X utf8 -B $code prep --out $out --approved-plan-sha $PLAN_READY_SHA
# Independent TRAIN-only full bank readback before approving actual PREP_READY.
& $py -X utf8 -B $code dry --out $out --approved-plan-sha $PLAN_READY_SHA --approved-prep-sha $PREP_READY_SHA
& $py -X utf8 -B $code train-A --out $out --approved-plan-sha $PLAN_READY_SHA --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA
& $py -X utf8 -B $code train-B --out $out --approved-plan-sha $PLAN_READY_SHA --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA
& $py -X utf8 -B $code eval --out $out --approved-plan-sha $PLAN_READY_SHA --approved-prep-sha $PREP_READY_SHA --approved-dry-sha $DRY_READY_SHA --approved-A-sha $A1200_SHA --approved-B-sha $B1200_SHA
```

Exit2 at eval = immutable scientific NO_GO; exceptions = engineering STOP. Preserve local private checkpoints, per-row/slot/source/hash data; publish only approved sanitized aggregate, code and provenance. No model promotion. If B passes, this driver does not implement or launch Stage2. Separate approval required. Never edit original B19 or original checkout; read only exact pinned historical inputs. No val waveform before final. Do not synthesize a label-consistent event from class predictions.
