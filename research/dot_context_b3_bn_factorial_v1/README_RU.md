# B3 — frozen BatchNorm × weights factorial: diagnostic NO-GO

**Не обучение, не recalibration, не новая модель.** B2c seed45 A90/B90 catastrophic NO_GO остаётся зарегистрированным. B3 исследует причины чистых выбросов после 180 совместных A/B updates, а не меняет этот verdict. Все гибриды только in-memory frozen inference; ничего не экспортировалось, optimizer_steps=0, production_pass=false.

Pinned LF fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, 110 source SHA, exact C1 parent and frozen A90/B90 exports, stock evaluator unchanged. Точные prior B2c PLAN/GATE/registered records/CSV receipts verified before start; весь исходный GATE пересчитан и совпал, no seed46/>90. 12 BatchNorm2d layers; подменяем только 36 running_mean/running_var/num_batches_tracked buffers; affine gamma/beta и все остальные weights с исходным донором, dtypes/shapes/counters checked; trained-parent counters +90 in all12 each. Seven states: Pp/Aa/Bb original; Ap/Bp trained weights+parent BN; Pa/Pb frozen parent weights+trained BN. Exact donor full/nonBN/BN state fingerprints and drift in run/PLAN.redacted.json and exact B3_REPORT. Prepare8.691s; Ap28.944, Pa29.585, Bp29.167, Pb28.094s; final report11.182s on G5. Four COMPLETE receipts verify immutable state before/after, 200 ordinary geometry+3400 aligned offsets (91 noisy physical FS clusters/8 clean speakers), 768 synthetic signed-event+192 clean-after rows (24 mathematical source clusters) per new state, all exact cross-state identity matches; no fresh E6 or independent semantic validation.

## Fixed failed clean cells
Before examining the hybrids, fixed each originally catastrophic scene's worst original offset among17. There were just **two scenes of one speaker per arm** (same seed, not independent repetitions). Measured same cell across all four factorial states; powers 10^(dB/10), positive excess relative parent. Thresholds predeclared: aggregate and median excess removal >=75%, stats-only same fixed cell >=6dB deterioration AND median original excess reproduction >=50%; both arms must pass. Practical additionally all native+allphase SDR/N/S/gain, synthetic signed positive/diff/null/outside and clean guards relative to own trained checkpoint and parent.

| metric | A / Ap / Pa | B / Bp / Pb |
|---|---:|---:|
| original worst allphase paired sliding degradation dB | +10.5867 | +10.1062 |
| parent BN restored worst allphase dB | +3.6457 | +0.7110 |
| trained BN only worst allphase dB | +10.6562 | +16.6766 |
| fixed-cell aggregate excess power removed | 84.52% | 100.00% |
| fixed-cell median removal | 89.57% | 100.00% |
| stats-only same fixed cell max dB | +7.1574 | +12.6552 |
| stats-only median reproduction fraction | 40.67% (FAIL) | 144.39% |
| strong directional BN | FAIL | PASS |
| practical noninferiority | FAIL (52/364) | FAIL (208/364) |

No catastrophic checks remain in Ap/Bp (0/132 each), but ordinary clean A hybrid still violates +1dB guard vs frozen parent, and both lose useful sound. The descriptive fixed interaction power fraction A +0.43564, B −0.15567; fixed interaction median dB +1.064/+0.599. Over all phases mean interaction −1.045/−1.892dB. Non-additive effects and very small original catastrophic cluster: do not infer BN as independent causal sole source.

## Quality tradeoff and interpretation
| restoration vs | Ap native ΔSDR | Ap native ΔN | Bp native ΔSDR | Bp native ΔN |
|---|---:|---:|---:|---:|
| own trained weights+own BN | −0.4084 dB | −4.2125pp | −0.6870 dB | −7.6247pp |
| frozen parent | −0.2150 dB | −2.8892pp | −0.5210 dB | −6.6069pp |

Ap failed 20 synthetic SDR, 8 plus gain error, 4 differential gain error checks (among others); Bp failed 54 synthetic SDR, 52 plus gain error, 52 differential gain error and 32 outside-window guards. All 364 practical and132 catastrophe guards per arm recorded numerically in B3_REPORT. Ordinary normalized grid D Pp=.114556/Aa=.122336/Bb=.117940 → Ap=.090694/Bp=.075285; Pa=.162806/Pb=.207291. Reducing grid dependence without preserving useful signal is not success. N is projection metric, not percent reconstructed. Results are exploratory on reused development and artificial synthetic panel, not production proof. Both strong BN and practical gates fail overall; do not blindly warm-continue or deploy these hybrids; prioritize independent semantically qualified sources. Frozen BN swap diagnosis not retraining with frozen stats: changing BN during training would change gradient and aux behavior, separate prereg if justified.

## Reproduce/provenance
Exact original B3 input package SHA42672ea5e77530001df5b72a5b973e2f56a7ec730bdd7bb19f4b7b22bf00b1aa (45914 bytes). Original nine input hashes in code/INPUT_MANIFEST.sha256.json; all runtime code exact. Use code/README_RU.md exact locked CLI with verified original B2c files and isolated LF pinned checkout. All six NumPy/mock tests rerun G5 PASS; actual hybrid receipts and aggregate row count verification completed. Public PLAN copy redacts only actual private path strings; actual raw PLAN SHA08713765a3b7f858f20b8ae6680922a27871b884454f067a847f94b2687ab510 recorded in original PREPARE/COMPLETE and report; do not run using redacted PLAN. Original full receipt SHA and public copy SHA in ORIGINAL_FILE_EVIDENCE.json. Seven-state B3_REPORT exact aggregate and COMPLETE; all four new aggregate receipts included; private scene/offset, source/speaker IDs and individual failure-cell data remain only in isolated private run. No waveform, weights, hybrid export, source roster or private rows in publication.
