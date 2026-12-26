# B2c v3 — exact runtime adaptation, same scientific A/B

История: v1 strict CUDA reflection backward unsupported (0 updates); v2 explicit reflection CPU primitive PASS, full CPU gradients failed predeclared maxabs (3ULP, 1.1444e−5, no init/updates); actual single-node custom CPU diagnostic BOTH independent cases bitwise exact all gradients, original thresholds unchanged. First CUDA candidate failed aux eval-mode cuDNN RNN backward (0 updates). Subsequent GRU reserve G5 diagnostic PASS both cases 194563/194579×.2: exact forward stock eval vs reserve, exact CPU all gradients and strict CUDA repeat, external BN/dropout eval, flags/RNG/buffers exact. No model was trained in any diagnostic. V3 is new plan and receipt chain, never rewrite older outputs.

V3 uses EXACT approved reflect_candidates.py SHA0a5ebba46213ac1c7f91c1f836b2d0d2ec1dce24d340b337f58244e7ec364b9e and gru_reserve.py SHA01a24ff8089369b3e2e2b9918a1b710da04dc7a8a36ea754542d3cacdbbf9245, frozen evaluator SHA703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84. No source/loss/weight/seed/threshold/optimizer change. Strict deterministic algorithms True/warn_only False, cuDNN enabled, TF32 off. A/B same original scientific protocol. Model train base unchanged except exact single-node reflect pad. Aux deterministic inference reference: stock eval no_grad, then reflect+GRU-only reserve forward: exactly four GRU leaf modules 56→28, 1 layer, bidirectional, internal dropout0; other modules eval. Match stock output bytes EVERY call; buffers/RNG/flags exact, restore original train flags. A evaluates no_grad, B only adds .05 aux gradient. If any difference, fail before current optimizer update. Quality over speed, extra reference forward deliberate. No inference averaging.

## G5 mandatory parity (fresh dirs)
Extract this ZIP once; same pinned repo and data used in v1. Existing stock frozen parent COMPLETE unchanged, evaluator stock. Old directories/logs exact original bytes, no rewrites. All historical receipt SHA hardcoded in runtime_evidence.py and trainer. GRU successful diagnostic path in G5: dot_inputs_gru_diag/run1 (use actual saved absolute path). Use actual failed v2 parity folder/actual raw log, and actual v1 failed run/gradient log. Do not format or recreate logs; exact SHA required.
    $scripts='<extracted_v3>'
    $repo='<same_pinned_repo>'
    $data=Join-Path $repo 'runs/sound_only_s45'
    $parent='<same_stock_C1_600.pt>'
    $parentSha=(Get-FileHash $parent -Algorithm SHA256).Hash.ToLower()
    $baseline='<same_original_verified_parent_eval_dir>'
    $old='<original_failed_v1_run_dir>'
    $oldLog='<original_v1_raw_gradient_error_log>'
    $v2Failed='<original_failed_v2_parity_dir>'
    $v2Log='<original_v2_raw_parity_error_log>'
    $gruDiag='<absolute_path_to_dot_inputs_gru_diag/run1>'
    $parity='<fresh_v3_parity_dir>'
    $run='<fresh_v3_training_dir>'
    python -X utf8 -B "$scripts/parity_det_stft.py" --repo $repo --data $data --parent $parent --parent-sha $parentSha --gru-diagnostic $gruDiag --failed-v2-parity $v2Failed --failed-v2-log $v2Log --out $parity

Parity binds actual GRU report4e82950c..., COMPLETE63d30075..., PLAN8161d456..., nested exact custom CPU report5f86a4a.../receipt5e3ce420..., failed CUDA PLANdda40e.../error loga40049..., failed v2 PLAN246408.../raw log4ca339.... Checks parent/state/repo/environment, no optimizer artifacts, no earlier READY or overwritten failure. Rerun full original strict parity on original synthetic case: CPU stock reflect FFT/input VJP, full C1 stock vs candidate CPU base/aux outputs/gradients, same v2 original maxabs≤1e−6 + relative L2≤1e−6 + allclose(rtol1e−5,atol1e−7) or exact. GPU candidate full VJP repeat byte exact, stock vs candidate frozen inference exact all outputs synthetic and 12 canonical val scenes (first2 metadata rows per group ×17 aligned offsets, 204 per model), exact bytes. No optimizer. Stock evaluator unchanged, existing original parent baseline reused only after this parity proof (no duplicate baseline evaluation). STOP if any error or missing PARITY_READY; no new workarounds.

    python -X utf8 -B "$scripts/b2c_train.py" init --repo $repo --data $data --parent $parent --parent-sha $parentSha --baseline $baseline --eval-script "$scripts/b2c_eval.py" --parity $parity --failed-run $old --failure-log $oldLog --out $run
    python -X utf8 -B "$scripts/b2c_train.py" gradient --out $run

New PLAN requires original v1 PLAN735de52c... and logb8e57b7c..., zero optimizer/READY, old parent/data/evaluator/baseline/runtime/source/order arrays unchanged. Saves PREVIOUS_FAILURE.json (v1), RUNTIME_EVIDENCE.json (actual historical v2/diagnostics), new immutable PLAN. Same train-only 16 batches per seed dry, .05 weighted ratio .005–.20, ≥12 nonzero, finite. No optimizer until GRADIENT_READY. No auto retune or bypass.

## After both parity and gradient READY
Follow README_V1_TRAIN_RU.md for unchanged block commands and gate evaluation. Keep same seed45/46 schedule, 25/50/75/90 each, both midpoint continue then 100/125/150/175/180. No changes to batch/group/physical source grouping/labels or objective. Both final gates required, final-report. README_EVAL_RU.md exact stock evaluation. If any actual quality guard or runtime error, stop; report separately, no production promotion. Reused val only exploratory, no E6. Private arrays/scene records stay G5, public aggregate sanitized paths/results/hash.

## Tests and limits
Seven NumPy trainer mock + six GRU guard mocks PASS, AST and exact helper hashes, missing historical evidence rejected. Actual successful engineering diagnostic described above was verified G5; no optimizer or Torch model in Dot. Actual V3 full parity and dry still mandatory. Original runtime failure artifacts retained.
