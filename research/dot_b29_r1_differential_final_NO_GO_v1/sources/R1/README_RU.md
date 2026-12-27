# B29 exact G5 code-only, stages separate root authorization
$root = dot_research, new sibling b29_differential_native_r1. Verified .venv Python; CPU prepare requires CUDA_VISIBLE_DEVICES=-1; all thread vars1 before import. Future GPU dry/train/eval fresh process remove CUDA_VISIBLE_DEVICES=-1, CUBLAS_WORKSPACE_CONFIG=:4096:8. Monitor hard wall and RAM/VRAM safety, no concurrent heavy tasks.

PowerShell:
$root='<ISOLATED_RESEARCH_ROOT>'
$py=Join-Path $root '.venv\Scripts\python.exe'; $code=Join-Path $root 'b29_differential_native_r1\b29_train.py'; $out=Join-Path $root 'b29_differential_native_r1\run1'; $prep=Join-Path $root 'b25b_target_active_native\run1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
Common args: --out $out --prep-run $prep --approved-prep-sha b62c0a7e156bcfb4a665525fb57ed52ed6998a2e1e8f36071358df29cf2c5f03 --approved-manifest-sha $MANIFEST
prepare: $env:CUDA_VISIBLE_DEVICES='-1'; & $py -X utf8 -B $code prepare <common>. Root verifies AUX_READY/independent all-row readback before dry.
dry: fresh CUDA process, env CUBLAS_WORKSPACE_CONFIG=:4096:8, remove CUDA_VISIBLE_DEVICES=-1. & $py -X utf8 -B $code dry <common> --approved-aux-sha $AUX --available-pair-seconds 1800
lock: same common+aux, --approved-dry-sha $DRY --available-pair-seconds <=1800
train-pair: same common+aux, --approved-dry-sha $DRY --approved-plan-sha $PLAN --stop $next_common_mark
eval: same common+aux, --approved-dry-sha $DRY --approved-plan-sha $PLAN --approved-A-sha $FINAL_A --approved-B-sha $FINAL_B. Exit2 NO_GO.
No execution until source QA/root. No waveform sharing; exact checkpoints/project-private pair bank retained locally. No optimizer in prepare/dry, no retry.
