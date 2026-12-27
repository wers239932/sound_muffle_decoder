# B25 metadata / TRAIN-only prep, native G5 code-only

No optimizer or model in this package. Actual root approvals separate, B23/B24 priority. Fresh direct child `run1`, persistent stage START/STOP no retry. Actual `plan` only metadata, `prep` exact canonical TRAIN waveform (no val/CAL/confirm/E6), new procedural source generation on G5 CPU. External supervisor logs immutable args/code SHA, resource/start/result, hard600s prep, no concurrent heavy process; terminate only own worker if timeout. Independent full bank/hash/source/physical/gate QA after PREP_READY. No data transfer, no publication of raw S/N/source IDs/voices.

```powershell
$root=$env:DOT_RESEARCH_ROOT
$py=Join-Path $root '.venv\Scripts\python.exe'
$code=Join-Path $root 'b25_transient_append_native\b25_prep.py'
$out=Join-Path $root 'b25_transient_append_native\run1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
& $py -X utf8 -B $code plan --out $out
# Approve full SHA of PLAN_READY.json, not plan contents by title.
& $py -X utf8 -B $code prep --out $out --approved-plan-sha $PLAN_READY_SHA
```

Exit2 = scientific/technical preflight NO_GO dose, or exception STOP. Preserve file receipts and rejected-slot reasons, no rerun/filter/replacement. If READY, train only separately implemented/reviewed matching runner with virtual original1600+append A/B480 and exact same planned order. This package deliberately does not train or read val waveform. Synthetic diagnostic recipes remain unrendered until future separately locked final evaluator. No independent source claim or production pass.
