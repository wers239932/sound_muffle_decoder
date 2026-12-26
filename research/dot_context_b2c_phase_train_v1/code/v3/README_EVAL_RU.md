# B2c · frozen milestone evaluator + matched gate

Дополнение к отдельному B2c phase-consistency trainer, **инференс/оценка, не обучение**. Публичный pinned source fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, точные read-only копии B2a helpers. Новая синтетическая панель seed **194557**, 24 физических synthetic source, first/repeat ×−12/−20 E/B, два raw/postD условия, 4 фиксированных offsets. B0/B2a synthetic seed не переиспользован; всё равно synthetic developmental, не реальная независимая панель. B1 NO_GO остаётся (23 actual sources <24), никакого E6 и promotion.

**Фиксация до тренировки**: b2c_eval.py SHA256 703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84. Exact helper hashes в MANIFEST; исходный B2a и upstream не изменены. Инференс только frozen модели, eval/no_grad, exact checkpoint SHA, pinned src and canonical val + train metadata checks. G5 real data/GPU neural inference в Dot не выполнялись.

## Проверено в Dot

- test_b2c_eval.py PASS: exact aligned target, all mocked strata, same-phase inflation guard, isolated clean catastrophic-tail guard (8dB one nonnative clip), wrong input SHA rejected, непротиворечивый green mock.
- Полная synthetic recipe seed194557 пройдена через настоящий pinned specsub_soft DSP и identity predictor (не модель): все 768 event rows, 192 clean-after rows, 24 source, finite; target+guard identity и no-bed center проверены. См. fresh_seed_dsp_test.json.
- Не тестировались реальный checkpoint API/GPU, canonical private val и реальная phase consistency training. Trainer должен freeze точный evaluator SHA и verify baseline COMPLETE до первого update.

## Почему этот опыт, а не новый loss на усиление событий

B2b matched exploratory (23 источника) показал gdiff raw~1, D≈.728 и model≈.28–.33; D сохранил существенную часть события в signed projection, декодер её ослабляет и увеличивает collateral differential energy. Нельзя объявить D absolute g-null false output (D содержит residual speech); маленькая проекция не информационно-теоретическая невозможность. B2a показывает измеренную зависимость от фазы сетки (cross ~7×same), простое усреднение не прошло quality guards. Поэтому B2c — **one factor** aligned consistency при одинаковой supervised phase augmentation A/B. Не добавлять одновременно event gain objective. Может улучшить устойчивость, но consistency легко достигается общим занижением сигнала; signed positive event metrics и абсолютные clean хвосты — обязательные veto. Даже green screen не доказывает улучшенного semantic context или первого шага; evidence-retention objective — отдельная будущая гипотеза, с достаточной независимой реальной панелью.

## CLI, G5 read-only inference

В каждом случае отдельная свежая папка; PRIVATE CSV содержат source/speaker/scene и SHA — **только локально**, не публиковать/не отправлять. Для публичного отчёта использовать aggregate.json без локальных путей, хеши и counts; GATE/COMPLETE/PLAN внутренние receipt для trainer.

Frozen parent C1@600 baseline evaluate один раз (seed=0 step=0, parent-sha равен model-sha):
    
    python b2c_eval.py evaluate --repo . --data runs/sound_only_s45 --model path/to/C1_600.pt --model-sha <C1SHA> --parent-sha <C1SHA> --arm parent --seed 0 --step 0 --device cuda --batch 8 --out runs/b2c_eval/parent

Для каждого A/B seed45/46 на 90 и 180; экспорт inference.pt, train receipt и training-plan-sha из trainer (точные идентичности):
    
    python b2c_eval.py evaluate --repo . --data runs/sound_only_s45 --model <run>/s45/A/step-000090.inference.pt --model-sha <inference_sha256> --parent-sha <C1SHA> --arm A --seed 45 --step 90 --training-plan-sha <TRAIN_PLAN_SHA> --train-receipt <run>/s45/A/step-000090.receipt.json --device cuda --batch 8 --out runs/b2c_eval/s45/A090

Затем B и gate:

    python b2c_eval.py gate --a runs/b2c_eval/s45/A090 --b runs/b2c_eval/s45/B090 --parent runs/b2c_eval/parent --out runs/b2c_eval/s45/gate090

Receipt COMPLETE.json: state=COMPLETE, mode=milestone, exact evaluator/model/parent/training_plan SHA, seed/arm/step, synthetic_seed, eval PLAN SHA, aggregate SHA, four PRIVATE file SHA/bytes/rows. Parent training_plan_sha256=null. No optimizer steps. Gate verifies all eval receipts, exact source helper hashes, aggregate and row identities; GATE.json state COMPLETE, seed/step, decision continue/no_go at90, pass/no_go at180, model_sha256={A,B}, baseline_sha256, training_plan_sha256, eval_receipts paths+SHA, evaluator SHA, synthetic_seed, all checks, production_pass=false. Only register via trainer following its contract.

## Exactly what is evaluated

Ordinary canonical val: 200 scenes ×17 offsets (native 0, 2048+128k, 3072+128k for k0..7), original B2a aligned geometry; D=(cross_rms−same_rms)/max(RMS true n on core,.001), spread; 200 geometry rows and 3400 quality rows. Physical target bytes exact, interior target±guard exact. Context changes at boundaries and future samples for interior phases, cannot pretend proof of pure stride. All phase metrics, real normal groups and clean. Scene/source/speaker/input/target/crop hashes equal across weights, group counts exact.

Fresh synthetic 24 source ×first/repeat ×−12/−20, raw_chain_true and postD_common_true (D(raw−) common outer context, unchanged own target+guard), offsets native0/fixed0 2048/2432/3968. 768 rows, signed plus/minus/differential gain, error, event SDR_add, outside RMS. Strict raw±, true±, e,s, condition input± and crop±/target± SHA identity across arms. Absolute null p95 diagnostic. Separate 192 clean-after rows: true N target±guard zero, actual earlier synthetic burst retained; taper outside guard, exact raw/input/noise/speech/target/crop SHA. Not real recorded speech/events. Same model/batch/CUDA semantics; no test audio export.

## Locked gate logic (both seeds separately, final180 only)

Primary matched B−A source cluster bootstrap (equal physical source means, seed194541, 4000 reps), no model selection by best intermediate. Both seeds need:
- delta_norm D ↓ ≥25%, paired CI upper<0; cross_norm and spread_norm ↓≥20%; same_norm no increase beyond min(.10×A,.005)+1e−8. If A delta/cross/spread nonpositive, no claim of relative success.
- Native noisy overall B vs A and frozen parent: SDR Δ≥−.05dB and paired CI lower≥−.10; N≥−.5pp, S≤+.5pp, gain error≤+.02. Worst each noisy group across all 17 offsets SDR Δ≥−.10 and absolute avg S≤5%. 
- Ordinary and synthetic clean-after native and any-phase worst paired sliding peak Δ≤+1dB, worst offset mean p95 Δ≤+.5dB, max absolute sliding across phases ≤parent+.5dB. Against A and parent as applicable; no clean mean hiding one loud glitch. 
- Synthetic each condition/history/level/4 offsets vs A and parent: p95 |g_minus| increase≤.01; positive gain error and differential gain error increase≤.02; event SDR_add Δ≥−.10dB; outside RMS ≤1.10×reference. Absolute null .10 shown diagnostically (not declared production pass).
- At90 ONLY catastrophic screen determines continue: >6dB worst paired clean sliding deterioration, synthetic event SDR_add loss >1dB, null p95 +>.2 in any stratum, for A vs parent, B vs A and parent. Full intermediate checks logged but not used for checkpoint selection. If catastrophe or incomplete receipt, no advance. Final180 decision pass/no_go per seed; both passing merely development phase stability screen, never exp11c replacement. 
- Continuous FP/min, unseen real sources, v4/voice safety and E6 remain unverified. If stability improves but physical positive metrics merely noninferior, name it as stability improvement not new background recovery. If clean/sign/event safety fails, reject B2c rather than tuning thresholds or mixing new objective.

No user data, weights, code changes to repo or training in this package.
