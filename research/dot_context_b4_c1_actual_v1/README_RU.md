# B4 — фактический frozen C1@600: NO_GO_SHARED_X_WITNESS

Два фактических CUDA-блока на G5 в отдельном рабочем каталоге, stock C1@600 (171043 параметров) закреплён по ранее проверенному SHA 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082. Исходный код fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, PyTorch 2.11.0+cu130, NumPy 2.2.6. Никаких optimizer/тренировки/изменения весов, B5 не разрешён, production_pass=false. B4 — oracle shared coefficient feasibility with target references known only for evaluation, not an inference method or measured recovery quality.

## Фактические блоки и контроль

- Synthetic full24: 24 math sources, 288 pairs, 2016 pair-method rows, 96 clean scenes (288 clean method rows), 64.922 s. C1 branch sum max abs 4.47035e-8, relative 1.00863e-7.
- Corrected B1 v2 **TRAIN-cache only**: 160 pairs/1120 method rows, 23.078 s; continuation_fit 111 pairs/60 physical FS, continuation_held 49/25, physical source overlap zero. 98/44 speaker codes, overlap17; parent pretraining **not** source-disjoint. This is a diagnostic split within prior TRAIN, not independent real holdout, no validation/E6.
- Both blocks completed and exact all-method scene/source/speaker/raw/D/q/event joins, clean raw/D input identity and aggregate replay passed using guarded combine_b4.py. Separate immutable COMPLETE and PLAN receipts; original CSV file hashes retained as provenance. Tests 5/5 and 2/2 local pass. GPU idle before each block. Both under1800s limit.

## Primary gates

Synthetic alpha1: X oracle passes witness 4/4 versus C1; plus error improves −.360 to −.382 and paired event SDR_add +4.043 to +4.567dB (source bootstrap CI positive). X vs oracle_P SDR_add +2.461 to +3.677dB but **distinct advantage 0/4** because null noninferiority. Clean parent worst sliding all/after −19.773/−19.674dBFS; mask −19.765/−19.666, add −67.805/−67.717, on synthetic probes only. No clean safety claim.

Continuation-held pooled strata (source clusters; higher gain not necessarily fidelity):

| alpha | sources | C1 gdiff | oracle_X gdiff | oracle_P gdiff | X vs C1 delta SDR_add | X vs C1 null p95 delta | witness |
|---|---:|---:|---:|---:|---:|---:|---|
| .25 | 9 | .21329 | .33132 | .27961 | +1.19230 dB | +.042902 | FAIL |
| .5 | 12 | .14363 | .28903 | .20082 | +1.57952 dB | −.001685 | PASS |
| 1 | 12 | .23190 | .47654 | .30885 | +2.93288 dB | +.013835 | FAIL |

Null limit delta≤.01; X witness only1/3. Distinct versus gain-only oracle_P 0/3 despite paired SDR improvements, due null noninferiority. Exact per-stratum mean/CI and gates in aggregate.json. Real-cache branch sum max abs1.78814e−7, rel1.14399e−7.

**Final: NO_GO_SHARED_X_WITNESS**, witness not universal and distinct false. No adoption, no B5 training, no inference-ready oracle or independent quality claim. Fixed lambda bound .5 gives unequal absolute correction energies for X/P, so this cannot establish matched-energy superiority. No repeat tuning or new threshold.

## Publication and reproduction

Exact guarded runtime code in guarded_code/; its original README describes the prospective protocol, not these executed results. Actual aggregate, PLAN, COMPLETE and COMBINED_DECISION copied byte-for-byte. Original local raw outputs contain only metric rows, no audio or weights; private CSV rows/source IDs are omitted from this public ZIP. The private owner archive retains exact CSVs/receipts for full replay; do not put it on GitHub. Public aggregate JSON includes source-cluster summaries only. Original hashes in COMPLETE and PUBLIC_PROVENANCE refer to local/private execution provenance; they do not expose source IDs.

For authorized reproduction, use the exact pinned repo and trusted checkpoint above; execute the two commands from guarded_code/README_RU.md using new output paths and the previously validated B1 v2 TRAIN-only cache, then combine_b4.py. No E6, no failed holdout, no optimizer. Public ZIP alone permits aggregate/gate and provenance audit, not re-reading private row joins.

Combined decision SHA116ed29d2de6abc8863fb411f88081e9e40867d266d1f6be1f95f9367dd2b251.
