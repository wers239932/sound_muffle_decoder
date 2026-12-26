# B2c v2 - детерминированная эквивалентная reflection STFT

B2c v1 G5 PyTorch 2.11.0+cu130 остановился сразу на seed45 base autograd.grad: RuntimeError reflection_pad1d_backward_out_cuda does not have a deterministic implementation. Ни optimizer step, ни GRADIENT_READY. v2 - отдельная инженерная версия runtime, не новая модель/loss. Не менять старые PLAN/receipt. Никакого отключения deterministic, warn_only, fallback, смены seed/weight/порога/target/architecture, E6 или upstream changes.

## Эквивалентность
Pinned fe16c5b: src/models.py:423 centered 512/128/512 reflect STFT C1 2s; src/sound_only_train.py:34 STFT cropped y 1s; src/losses.py:179–180 STFT N,S 1s. Aux eval один C1 STFT. Reflection pad backward CUDA не поддерживает strict deterministic в PyTorch 2.11 (официальная документация https://docs.pytorch.org/docs/2.11/generated/torch.use_deterministic_algorithms.html). ReplicationPad2d в model time padding документирована deterministic, её и iSTFT не меняем.

Для p=256: P(x)=cat(x[...,1:p+1].flip(-1), x, x[...,-p-1:-1].flip(-1)); reflect без повторения endpoints, 16000→16512, 32000→32512. Затем исходный torch.stft(P(x),512,128,512, same Hann,center=False, same normalized/onesided/complex). Выход 257×126 или 257×251. Jacobian - линейное копирование/разворот; P^T g складывает центральный gradient с развёрнутыми левой/правой частями, без reflection atomic accumulation. NumPy exact padding и analytical adjoint vs direct accumulation PASS.
Scoped monkeypatch torch.stft только внутри B2c base and aux forward, разрешает float32 2D lengths16000/32000, FFT/Hop/window512/128/512, centered reflect, complex. Unexpected args/call count → STOP. Strict deterministic flag, восстанавливает original callable even on error. Base inventory four calls [(8,32000),(8,16000)×3]; aux one [(6,32000)]. Same runtime A/B, evaluation stock STFT untouched (frozen b2c_eval.py SHA703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84).

## Mandatory parity BEFORE v2 init, gradient, optimizer
Dot lacks Torch; 6 new NumPy/mock tests and 7 trainer tests PASS, NOT actual Torch/CUDA parity. On authorized G5 use same pinned repo, stock C1_600.pt and original verified parent baseline. Use actual v1 failed run and error log, UTF-8. If only console transcript, save accurately observed error transcript with source annotation, no invented evidence.

    $scripts='<extracted_v2>'
    $repo='<same_pinned_repo>'
    $data=Join-Path $repo 'runs/sound_only_s45'
    $parent='<same_C1_600.pt>'
    $parentSha=(Get-FileHash $parent -Algorithm SHA256).Hash.ToLower()
    $baseline='<same_verified_parent_eval_dir>'
    $old='<original_failed_v1_run_dir>'
    $errorLog='<actual_v1_UTF8_failure_log>'
    $parity='<fresh_parity_dir>'
    $run='<fresh_v2_training_dir>'
    python -X utf8 -B "$scripts/parity_det_stft.py" --repo $repo --data $data --parent $parent --parent-sha $parentSha --out $parity

No optimizer in parity:
1) CPU exact explicit vs stock reflection pad, complex STFT forward, scalar objective, input VJP both lengths.
2) CPU stock vs adapter full C1@600 synthetic 8 views (noise proxies, no recordings), exact initial/RNG, train-mode base and eval-mode aux. Exact forward all output fields, base/aux scalar, legacy stats, BN buffers and RNG; actual parameter and input VJP each exact OR allclose(rtol1e-5,atol1e-7) AND maxabs≤1e-6 AND relative L2≤1e-6. Zero/unused gradient inventory identical.
3) Strict CUDA adapter full synthetic C1 base/aux forward/input+parameter VJP repeated twice, require bitwise all outputs/gradients/buffers/RNG. Any unsupported op STOP; no fallback.
4) Frozen parent GPU stock vs adapter no_grad forward bitwise exact (all model output tensors synthetic; 12 deterministic ordinary val scenes = first2 metadata rows per group, all17 aligned offsets =204 input views per model, no score selection). Val already viewed developmental cache, runtime equivalence only, NOT tuning/quality/promotion. Canonical val+train metadata checked. Existing stock baseline exact with same original stock evaluator, no recalibration/rewrite.
Only verified parity_report.json and PARITY_READY.json permit next stage. If failure, preserve partial PLAN and actual error log; no optimizer.

    python -X utf8 -B "$scripts/b2c_train.py" init --repo $repo --data $data --parent $parent --parent-sha $parentSha --baseline $baseline --eval-script "$scripts/b2c_eval.py" --parity $parity --failed-run $old --failure-log $errorLog --out $run
    python -X utf8 -B "$scripts/b2c_train.py" gradient --out $run

V2 init verifies original exact v1 trainer SHA fd2319a95a447e6bab2cf2f064553e9dea89fdf1a024aa65214b41e1e8a2fe42, old no optimizer artifacts, actual CUDA determinism error, old PLAN/orders SHA, same parent/state fingerprint/data/seed orders/eval baseline/repo/runtime. Locks new adapter+parity script SHA, new prereg plan and immutable PREVIOUS_FAILURE.json with old PLAN/orders/log SHA. Old run and parent baseline untouched. Same train-only gradient dry sixteen batches/seed, median .005–.20 ratio, ≥12 nonzero, no optimizer/no retune. STOP if no GRADIENT_READY.

## After READY only
Follow README_V1_TRAIN_RU.md commands and power-shell examples for blocks25/50/75/90 ×2 arms/seeds; both seed90 continue before any >90. 100/125/150/175/180 and exact gates/final-report. Difference only new v2 parity/init/reflect adapter. Same scientific primary+strict clean/positive/event/null, frozen stock eval logic README_EVAL_RU.md. No production promotion or extension. Public only aggregate numerical results/hash (strip private paths). PRIVATE arrays/scene/speaker IDs remain G5.
