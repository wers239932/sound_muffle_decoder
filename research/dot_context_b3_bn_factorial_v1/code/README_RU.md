# B3 · frozen weights × BN buffers factorial после B2c 45@90 NO_GO

Факт B2c: matched A90/B90 seed45 180 total updates; B улучшил D против A −3.59% с CI<0, но relative target−25% не выполнен, B D≈.11794 хуже frozen .11456; BOTH shared continuation arms catastrophic clean tail +10.106/+10.587dB против C1 parent. Официальный NO_GO зарегистрирован exit2, seed46 и >90 не запускались. Не менять эту остановку. Не утверждать, что любой warmstart плох: common augmentation, 6 interior+2 native views, base supervision, BN updates, LR and actual changed weights bundled. B3 только изолирует уже случившийся shared drift.
Ранее p19_bn_recalibrate.py R2e21 reset/recalibration на 720 mixed TRAIN не прошла все три guards (clean max vs exp11c после recal +8.60/+13.98/+4.62dB, results/metrics/p19_bn_e21.csv). B3 не recalibration и не новый loss.

## Exact states
Seven factorial states, three originals reused after strict readback, four NEW inference diagnostics only:
Pp parent weights + parent BN;
Aa / Bb trained A90/B90 weights + own BN;
Ap / Bp trained A90/B90 weights + parent BN;
Pa / Pb parent weights + each trained BN.
Stock SingleStageGRUUNet 171043 params, 12 exact BatchNorm2d layers (8 encoder/decoder/fuse +4 dual path norms). Swap ONLY running_mean, running_var, num_batches_tracked (36 buffers), exact dtype/shape/finite, nonnegative variance. BN affine gamma/beta stays with weights. Verify every tensor/hash; counters trained−parent =90. No BN recalibration/train-mode forward, no model export, no optimizer/updates/E6. Diagnostic hybrids exist in memory, not deployable checkpoints.
Strict original run identity: exact v3 trainer SHA f44ebb0795..., parent and A/B stock export SHA/step90 train receipts/checkpoint sidecar, original registered gate seed45 step90 NO_GO catastrophic_failed2, no seed46 or >90. Original evaluator exact SHA703e9db0..., prior model/runtime/data/PLAN/COMPLETE/CSV hashes, exact matched content identity, same gate receipts; recompute entire original gate and compare all metric/check JSON content to old gate. Original baseline reused only after all match.

## G5 run (all paths actual existing; outputs fresh)
Use same pinned checkout and device/runtime as prior B2c evaluator. No new dataset, only original canonical val.npy/val.json/train.json metadata fingerprints; train.npy not read. All private raw IDs/CSV work stays G5. New output outside original run dirs.
    python -X utf8 -B b3_factorial.py prepare --repo <same_pinned_repo> --data <same_sound_only_s45> --run <original_B2c_v3_run_dir> --parent-eval <original_parent_eval> --a-eval <original_seed45_A090_eval> --b-eval <original_seed45_B090_eval> --gate <registered_original_Gate.json> --out <fresh_B3_dir>

Prepare verifies original receipt hashes, stock parent/A/B donor state SHA, actual model architecture, no optimization. If mismatch stop. Does not run hybrid inference. Run each separately, preserve COMPLETE receipts:
    python -X utf8 -B b3_factorial.py evaluate --out <B3_dir> --state Ap
    python -X utf8 -B b3_factorial.py evaluate --out <B3_dir> --state Pa
    python -X utf8 -B b3_factorial.py evaluate --out <B3_dir> --state Bp
    python -X utf8 -B b3_factorial.py evaluate --out <B3_dir> --state Pb
    python -X utf8 -B b3_factorial.py report --out <B3_dir>

Each hybrid same frozen stock B2c evaluator functions, exact canonical val200 ×17 offsets, pre-existing synthetic seed194557 24 math sources 768 signed event +192 clean-after rows, no fresh semantic/source independence claim. Same batch8 and exact scene/target/crop/synthetic identities across original and all hybrids, matched prior data. State digest pre/post eval identical. Each writes PRIVATE CSVs, aggregate and COMPLETE; if partial output leave untouched and stop, don't overwrite, report blocker. No raw audio output. All original three state evals reused, no re-evaluation; 4 new states only, per state ordinary3400 + synthetic/clean-after fixed protocol.

## Preregistered attribution and practical screen
Retrospective diagnostic, not model selection or deployable validation. On each originally failed clean scene in A/B (max original paired sliding max Δ over 17 offsets >6dB), freeze one worst original offset per scene, ties smaller offset. Compare SAME scene/offset in all four states. Convert reported sliding RMS dBFS to linear power 10^(dB/10). Original excess E=Tt_power−Pp_power>0, residual excess restored=max(Tp_power−Pp_power,0), stats-only excess=max(Pt_power−Pp_power,0).
Strong directional BN lead per arm: ≥75% aggregate original excess removal AND ≥75% median per scene, and stats-only causes ≥6dB deterioration on any same original failed cell AND median stats-only excess/original excess ≥.5. Both A and B required (same seed, not independent experiments). Report worst paired tails over ALL clean scene/offsets, fixed cell counts/speakers, median/aggregate removal, stats-only reproduction, interactions Tt−Tp−Pt+Pp in dB and power (descriptive, not additive causal proof). Positive result may indicate BN-weight compatibility rather than independent root cause; negative doesn't exclude all BN effects.
Practical counterfactual per arm additionally all unchanged B2c native+allphase noisy SDR/N/S/gain, synthetic signed positive/diff/null/outside-event/clean-after, ordinary perclip worst clean/+mean p95/+absolute guard vs trained original AND frozen parent. Existing phase-improvement primary intentionally excluded (B3 isn't phase training), D/cross/same/spread measured; A original vs parent known catastrophic control excluded from hybrid guard while still reported in original gate. No tuning. Both arms strong+practical merely mechanism/safety signal, never production or deploy candidate. If not both, stop blind warm continuation and prioritize independent source qualification. A base train-mode BN uses batch stats; restoring parent running stats on A may diagnose how inference-only fixed buffers behave without retraining; no claims about B training with fixed stats (aux depends on eval BN). Even both passes need separate independent panel + predeclared experiment before optimizer.

Public release ONLY aggregate numerical B3_REPORT.json and hash receipt (no individual source/scene/speaker IDs, no private local paths); PLAN, PRIVATE_failure_cells.csv/other PRIVATE CSVs local only. No waveform/weights in this code ZIP. Results can't support new independent real-source panel or production; B1 remains NO_GO until independent semantically verified sources.

Dot checks: six NumPy/mock tests PASS, exact BN donor swap/affine state, bad variance/counter reject, illustrative attribution/reproduction/guard filtering failure, exact evaluator/source hash, AST. Actual Torch/GPU not run in Dot; G5 must validate prior receipts and actual stock export state.
