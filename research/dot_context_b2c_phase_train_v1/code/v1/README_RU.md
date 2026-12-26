# B2c: один фактор — consistency aligned inference waveform

Строго исследовательская, заранее фиксированная A/B продолжительная проверка stock C1@600. B1 NO_GO (23<24 реальных eligible sources), ни порог, ни panel не меняем. B2a реальные 91 noisy FS: cross=.13361, same=.01905, D=.11456 CI[.09516,.13581], механизм сильный; orbit8 качество НЕ прошло (worst clean +9.41dB). Fresh synthetic B2a 0/12 gates, усреднение не принимаем. B2b на 23 rejected-real FS диагностически показывает, что D сохраняет gdiff≈.728, C1≈.279 и снижает null; не использовать как acceptance. Опасность consistency — просто занизить полезный сигнал, поэтому supervised base + строгие положительные и clean-tail veto.

## Locked experiment
Pinned fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, stock 171043-param C1@600 exactly, actual source SHA for all 110 src/*.py, exact canonical train/val four files, no E6/raw/network. Plan binds actual source code, frozen evaluator SHA703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84, parent weights+fresh baseline receipts, runtime, data, order/RNG.
2 seeds 45/46 × A/B ×180 = max720 AdamW updates. LR1e−4 cosine→1e−5, wd1e−4, combined grad clip2, deterministic CUDA/TF32 off. No auto fallback, no weight/seed/threshold retuning.

Each seed 180×5 unique base clips=900 (clean180, noisy repeat270/impact180/tonal135/nature90/texture45), round-robin physical source within group, distinct physical source per batch. Each update eight views, 3 same-original pairs with distinct phase k0..7 within one interior block d=2048+128k or 3072+128k, and 2 native anchors d0. Three of every five steps clean pair, two steps clean native anchor: 288/1440 clean views (20%). A/B exactly same order, labels, original target, phase exposure, eight-view bytes, initial state, LR and RNG. Shifted windows include up to248 ms future; phase, boundary and context bundled, not isolated stride causality. All aligned target and interior ±2048 guard hashes must match. No inference averaging.

A and B both unchanged legacy sound_only_train.objective over full aligned 1s waveform for ALL eight views, standard model.train path (BN/dropout active). After base backward, both compute second deterministic model.eval forward of same six paired views; no dropout, BN buffers frozen, CPU/CUDA RNG unchanged (exact checked), restores train mode. B only adds weight .05 × symmetric Huber on normalized aligned output diff on core 2048:13952: SmoothL1((y0−y1)/max(RMS(N_core),.001),0,beta=.1); A coefficient0 (same eval forward under no_grad). Separate backward equivalent summed gradient, before combined clip/AdamW, avoids holding both graphs. Do not force phase if this shrinks genuine positive evidence. Parent comparison mandatory. Training-only gradient dry first16 batches each seed: median .005≤(.05*||aux grad||/||base grad||)≤.20, ≥12 nonzero, finite, no optimizer, ephemeral BN, no auto adjustment. Actual G5 failure → stop, record it.

## Run on authorized G5 (PowerShell)
Extract ZIP once into new script directory (all files flat). Use the same read-only pinned repo throughout, no git updates while plan active. Existing canonical arrays and exact C1_600.pt supplied by operator. Run each command independently, check exit/receipt before next. No uploading data/private perclip rows. Absolute paths recommended.

    $scripts = '<extracted_B2c>'
    $repo = '<pinned_repo>'
    $data = Join-Path $repo 'runs/sound_only_s45'
    $parent = '<stock_C1_600.pt>'
    $parentSha = (Get-FileHash $parent -Algorithm SHA256).Hash.ToLower()
    $run = '<fresh_private_training_output>'
    $eval = '<fresh_private_eval_parent_dir>'
    python -X utf8 -B "$scripts/b2c_eval.py" evaluate --repo $repo --data $data --model $parent --model-sha $parentSha --parent-sha $parentSha --arm parent --seed 0 --step 0 --device cuda --batch 8 --out $eval
    python -X utf8 -B "$scripts/b2c_train.py" init --repo $repo --data $data --parent $parent --parent-sha $parentSha --baseline $eval --eval-script "$scripts/b2c_eval.py" --out $run
    python -X utf8 -B "$scripts/b2c_train.py" gradient --out $run
    python -X utf8 -B "$scripts/b2c_train.py" status --out $run

Before optimizer, confirm exact baseline COMPLETE, PLAN.json and GRADIENT_READY. Actual model/Torch CUDA not tested in Dot; no workaround if deterministic CUDA/dry gradient fails. Dry report nonzero optimizer steps impossible (no optimizer constructed).

Call one common block at a time:
    python -X utf8 -B "$scripts/b2c_train.py" train-block --out $run --seed 45 --stop 25
    python -X utf8 -B "$scripts/b2c_train.py" train-block --out $run --seed 45 --stop 50
    python -X utf8 -B "$scripts/b2c_train.py" train-block --out $run --seed 45 --stop 75
    python -X utf8 -B "$scripts/b2c_train.py" train-block --out $run --seed 45 --stop 90

Repeat for seed46 to 90, complete both paired milestone evals per seed before any >90. Each block commits A and B to immutable step-*.pt, SHA sidecar, receipt, exact optimizer/scheduler/RNG/history; stock step inference.pt only at 90/180. Driver verifies paired history/input/target/LR/RNG after each common mark and prior receipt hashes on resume. B catches up exact next common mark if A already committed. Never manually overwrite checkpoint. If complete .pt orphaned but no receipt: after active process ended, 'recover --out $run --seed 45 --arm A' verifies checkpoint, prefix/peer history and finalizes sidecar/export/receipt, no training. If only .tmp exists, preserve; do not promote. Stale active.lock: only operator after confirming process stopped and preserving lock bytes; no automatic lock deletion. No automatic retraining from scratch.

Milestone example:
    $seed = 45
    $step = 90
    $planSha=(Get-FileHash "$run/PLAN.json" -Algorithm SHA256).Hash.ToLower()
    $tag=('step-{0:D6}' -f $step)
    $adir='<fresh_eval_45_A090>'
    $bdir='<fresh_eval_45_B090>'
    $gate='<fresh_gate_45_090>'
    $ar="$run/s$seed/A/$tag.receipt.json"
    $br="$run/s$seed/B/$tag.receipt.json"
    $asha=(Get-Content -Raw -Encoding UTF8 $ar|ConvertFrom-Json).inference_sha256
    $bsha=(Get-Content -Raw -Encoding UTF8 $br|ConvertFrom-Json).inference_sha256
    python -X utf8 -B "$scripts/b2c_eval.py" evaluate --repo $repo --data $data --model "$run/s$seed/A/$tag.inference.pt" --model-sha $asha --parent-sha $parentSha --arm A --seed $seed --step $step --training-plan-sha $planSha --train-receipt $ar --out $adir --device cuda --batch 8
    python -X utf8 -B "$scripts/b2c_eval.py" evaluate --repo $repo --data $data --model "$run/s$seed/B/$tag.inference.pt" --model-sha $bsha --parent-sha $parentSha --arm B --seed $seed --step $step --training-plan-sha $planSha --train-receipt $br --out $bdir --device cuda --batch 8
    python -X utf8 -B "$scripts/b2c_eval.py" gate --a $adir --b $bdir --parent $eval --out $gate
    python -X utf8 -B "$scripts/b2c_train.py" register-gate --out $run --seed $seed --step $step --gate "$gate/GATE.json"

Repeat analogous seed46. At90 no_go (catastrophic) stops both; only after both seed90 continue, run each seed next stops100,125,150,175,180. At180 both final matched gates required, no further iterations or choosing best intermediate:
    python -X utf8 -B "$scripts/b2c_train.py" final-report --out $run

See README_EVAL_RU.md for exact gate logic and fresh seed194557 independent mathematical evaluation. Reused real val 200 remains developmental. Primary geometry D reduction≥25% with paired CI upper<0, cross/spread each↓20%, same no inflation. Native and all-phase quality against A and parent; absolute and paired clean tails, clean-after-prior, signed positive, null and differential event guards. Review both seed final status. Even pass = paired exploratory stability screen, NOT new production model, no semantic proof or independent real-source test. Final no_go if any seed fails. No E6 or test. Public only aggregate numerical fields/decision/hashes; remove local file paths; PRIVATE CSV and canonical waveform/metadata stay G5.

## Dot tests and limits
Seven NumPy/mock trainer tests PASS: source schedule, exact target bytes, mocked deterministic eval auxiliary state and RNG guards, wrong receipts/paired histories reject. Evaluator helper hash exact and independent mock/DSP recipe tests PASS (see included logs). Neither actual Torch/CUDA model nor optimizer/resume was run in Dot; G5 must first provide gradient dry and legitimate checkpoints. No raw audio, user data or weights in package. 
