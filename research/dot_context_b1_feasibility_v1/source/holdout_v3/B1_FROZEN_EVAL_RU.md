# B1 frozen evaluators (fresh synthetic + real heldout)

Отдельные файлы, исторический B0 evaluator и upstream не изменены. Пакет для G5 read-only preparation/inference/postprocessing, не training driver. Все приватные panel/row файлы остаются на G5; для публикации только агрегаты, SHA-256 и counts. В Dot cloud проверены синтаксис, fresh synthetic DSP controls, mock report и real-event scoring на искусственных данных. **Никакие приватные данные или модельные веса в Dot не читались; GPU inference/реальный heldout preflight ещё не выполнен.**

## Freeze перед первым B1 optimizer update

**v3 source identity fix (до обучения):** физический Freesound ID нормализуется в freesound:<positive integer>; file-name takes и ведущие нули объединяются. Разрешены fold1–3 train, fold4 val, никакой fold5, ambiguous/category>49 reject. b1_core.py SHA 05247189e3cf481ea793223f05f272145a20cfa92f94271a8d3ae0272e6c4d97 требует эту форму source_id и train plan. Real heldout verifier требует ровно одну val row ×3 α на каждый FS ID; real report проверяет это заново, synthetic IDs только dev:sourceN. Исторический B0 не изменялся; B1 до первого update пересобирается/фиксируется по корректной физической source identity.

- fresh synthetic panel seed **194527**, отдельно от просмотренного B0 seed194511. b1_synthetic_eval.py SHA-256 43d36d5db3269c12859ea5efa411e2a665490992656f51dea75c6fb769c38e2a. context_core.py SHA 139960cc33076c6cfc62360d4604e35cf4445a75a7d6a1f15a4be58ae1b3f9c1. Предзарегистрировать одинаковый source count 24 (на cal/dev соответственно, 24 каждого уровня/history) и primary-only protocol для всех checkpoint. Синтетическое development replication, не independent real test.
- Real heldout controlled deletion panel seed **194531**, frozen actual val source clusters min24 target32, one actual accepted val mixture per Freesound source, all 3 alpha from same accepted row; 72–96 pairs minimum/design. Но ещё не подтверждено, что canonical val имеет столько пригодных независимых source с prior/target energy-rise. Если нет — stop/unready и сообщить; не подбирать/подменять панель. Это known val dev, не новая запись и не E6.
- b1_real_holdout.py SHA 4457492aa3e675af298ceb3a520cd316ed080cf64276a150f5c6701d74b1d6de; b1_eval_report.py SHA b64d1d4a150157a0a246626058aaa880b33bf260a5192133c91c16b7b663a075. Real prepare verifies canonical val.npy/json and train.json digests, all val input hashes, no val/train source or speaker intersection. D(S+N) roundoff audited; if outside 1e−5 rel or abs stops raw reconstruction. No train waveform loaded. Freeze READY manifest hash, do not regenerate with new parameters after results. Any code/hash mismatch stops predict.

## 1. Prepare real heldout before training

    python b1_real_holdout.py prepare --repo . --val runs/sound_only_s45 --train-meta runs/sound_only_s45/train.json --out runs/b1_real_holdout_v1

Private files: PRIVATE_panel.npy, PRIVATE_q.npy, PRIVATE_meta.json (do not publish), manifest.json (file/code SHA and aggregates), READY.json (ready:true, state:READY, count, sources, manifest_sha256). If insufficient eligible, status.json ready:false; no READY. Deterministic controlled deletion, not actual isolated source: prior and target energy rise qualified, W=128ms, alpha 1/.5/.25; alpha not E/B −12/−20, report E/S/E/B distribution (undefined near-zero references excluded). Both raw pair members generated together from true S,N, full4s D, exact q. Existing B0 context suite separate. Never use heldout pairs to train or calibrate λ.

Val reconstruction standalone audit (after locked plan, no train selection): 

    python b1_eval_report.py audit-val --repo . --data runs/sound_only_s45 --out runs/b1_val_replay_audit

Existing cached X not modified. Audit aggregate exact/median/p95/max delta only; discrepancy blocks reconstructed raw-chain claim, not cached-X val evaluation.

## 2. Inference at immutable checkpoints (same four conditions/arms at each milestone)

Use stored checkpoint and explicit verified SHA. Both C1 arms A/B and frozen C1 use C1 crop; stock C0 uses C0 crop. Exact output required before trainer eval registration. Real heldout receipt:

    python b1_real_holdout.py predict --repo . --panel runs/b1_real_holdout_v1 --model path/to/A090.pt --model-sha <sha256> --arm C1 --device cuda --batch 4 --out runs/b1_eval/s45/A090_real

Writes summary.json (state COMPLETE, model_sha256, panel_manifest_sha256, panel_ready_sha256, arm, condition_rows, private_rows_name/private_rows_sha256/private_rows_bytes, aggregate_sha256), aggregate.json and PRIVATE_model_probe.csv. Two conditions raw_chain_true and postD_common_true, keep both separate. Decoder-only uses common outer D(raw−) context, exact target+guard per member, no raw swap ambiguity. 10 content and panel hash fields per pair matched across weights; evaluator reports only count of verified rows/fields. Real model probe has actual prior/target energy-rise, not hand-labeled first/repeat. For full original 200-scene normal/clean validation use existing frozen private_val.py run from previous evaluator, same arm/model at each checkpoint. Do not duplicate or replace cached X.

Fresh synthetic one model/arm per directory, same fixed seed/count and primary-only:
    
    python b1_synthetic_eval.py --repo . --model path/to/A090.pt --arm C1 --device cuda --sources 24 --primary-only --out runs/b1_eval/s45/A090_synth

Actual model path checkpoint SHA recorded by evaluator. Full raw-chain true, postD common true, sham; outputs model_probe.csv including fixed panel_seed plus 8 SHA fields (raw±, condition input±, e, s, true±). Strict cross-arm check requires exact same content, not merely scene IDs. Model_probe also logs raw D profile changes. Separate clean_after_probe.csv: speech-proxy-only target after actual synthetic preceding transient (zero true N over target+guard, taper outside, neighboring event retained), true/sham/zero-past conditions; 5 content hash fields. No new positive attack in this null target. Both outputs are synthetic, not proofs of real event recovery; don't publish raw rows unless authorized (aggregate is enough). --primary-only reduces runtime of fixed B1 task, not a semantic history experiment; if later testing semantic effect, pre-register separate full true/wrong-past/future experiment (B0 conditions remain available). Fresh seed DSP-only controls checked; model probe not run on Dot.

## 3. Strict report

Example each time same four complete directories; replace A/B filenames accordingly:
    
    python b1_eval_report.py real-events --a A/PRIVATE_model_probe.csv --b B/PRIVATE_model_probe.csv --c1 frozenC1/PRIVATE_model_probe.csv --c0 stockC0/PRIVATE_model_probe.csv --condition postD_common_true --out report_real_postD
    python b1_eval_report.py events --a A/model_probe.csv --b B/model_probe.csv --c1 frozenC1/model_probe.csv --c0 stockC0/model_probe.csv --condition postD_common_true --out report_synth_postD
    python b1_eval_report.py clean-after --a A/clean_after_probe.csv --b B/clean_after_probe.csv --c1 frozenC1/clean_after_probe.csv --c0 stockC0/clean_after_probe.csv --out report_clean_after
    python b1_eval_report.py real --a A/PRIVATE_rows.csv --b B/PRIVATE_rows.csv --c1 frozenC1/PRIVATE_rows.csv --c0 stockC0/PRIVATE_rows.csv --out report_original_val

Also real-events and events condition raw_chain_true and the other seed. Do not mix raw vs postD. For synthetic repeat −12/−20 and real controlled deletion α strata, primary p95 |g_null| B≤min(.10,C0+.02), paired improvement ≥.05 and ≥20% relative to A with source-cluster CI lower>0. Synthetic first absolute null and noninferiority ≤A/C1+.02. All true positive/diff signed error Δ≤+.02, event SDR_add Δ≥−.1dB, outside mean dB Δ≤+1 (RMS physical floor 1e−5) against A/C1; real controlled deletion includes plus/minus S≤5% and Δ≤+1pp. Clean-after-context separate target positive? No true event in target, mean RMS/p95, max sliding/nonoverlap and worst perclip RMS degradation≤+1dB vs A/C1. Original val normal groups no ΔSDR<−.1 or ΔN<−1pp, S≤5/+1pp, gainerror +.02; clean absolute and perclip +1dB. See frozen B1 design README for training and broader gates. Missing source/row/content identity rejects. All screens developmental, no production pass, E6 closed, continuous FP/min calibration not established, v4/voice safety separate. Never drop a failing stratum to rescue a checkpoint.

Test commands (no private data): test_report.py (strict content hash mismatch rejection and clean tail veto despite mean pass), test_real_holdout.py (actual scored q on synthetic oracle/false template). Results in text files. DSP-only fresh seed control results in fresh_seed_dsp_physical_id/. No model quality claims.
