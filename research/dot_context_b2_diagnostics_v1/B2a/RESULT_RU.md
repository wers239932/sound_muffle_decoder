# B2a — frozen phase/geometry diagnostic, 2026-12-26

**Practical grid signal: PASS. Orbit8 adoption: NO-GO. No training, no production pass.**

Выполнены два независимых зарегистрированных блока на Gigabyte G5 / RTX4060, Torch 2.11.0+cu130. Входные архивы и внутренние SHA проверены. Источник: detached fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, 110/110 точных исходных SHA (LF; штатный Windows CRLF checkout давал 109 отличий, guard не ослаблялся). C1@600 SHA 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082. Canonical val/train metadata verified by ordinary plan, no train waveform/E6. Actual runtime code unchanged from input ZIP. 7 analytic tests and both full mock report checks passed. The public copy of test_b2_phase.py replaces only the original computer-specific pinned-repo path with the B2A_PINNED_REPO environment variable; the actual G5 test run injected the exact verified pinned path in the test module without changing any source guard or runtime script. Original input manifest retains original test hash; published manifest hashes the portable copy. Actual G5 tests read no real waveform/model data.

### Ordinary — COMPLETE
20:10:07.906–20:10:29.422 UTC, elapsed 21.499s, 200 scenes / 91 noisy physical sources / 8 clean speakers. 3400 frozen inference inputs; 200/1000/3400 rows readback and receipt SHA PASS. All private rows omitted.

Noisy normalized phase contrast D = 0.11456, source cluster CI95 [0.09516, 0.13581]; same 0.01905, cross 0.13361 (~7.01×), practical screen PASS. By group D: repeat 0.14535, impact 0.14616, tonal 0.09917, nature 0.06402, texture 0.04902. Repeat/impact cos >0.98. This is geometry/future-exposure evidence, not isolation of stride causality (context edges and BiGRU change).

| orbit8 minus | SDR dB, source mean | 95% CI | S pp | clean paired p95 mean dB | clean worst paired sliding dB | gate |
|---|---:|---|---:|---:|---:|---|
| native | +0.14179 | +0.01822, +0.29946 | +0.20297 | -1.01457 | +9.41230 | FAIL |
| fixed0 | +0.09497 | -0.01386, +0.22599 | +0.15522 | -0.38820 | +7.18164 | FAIL |
| same2 | +0.09328 | -0.01622, +0.22642 | +0.15865 | -0.36004 | +8.25880 | FAIL |

Average clean improves, but worst paired sliding violates +1dB in all comparisons; interior vs native includes future context. Do not adopt ensemble.

### Mathematical synthetic — COMPLETE
20:10:56.679–20:11:33.272 UTC, elapsed 36.578s. 24 synthetic source clusters / 96 base pair designs, 9792 inference inputs, 576/1440/4896 private rows all checked, postD target + guard and sham exact. C0 input invariance only. All 24 geometry strata D≈0.0980–0.1065. Orbit8 exploratory noninferiority 0/12 vs native, 0/12 vs fixed0, 0/12 vs same2. Event addition SDR vs native falls −0.110…−0.123dB across strata; differential gain decreases about 0.010–0.014. In postD common repeat: at −12dB null |g−| p95 0.1107→0.1119; −20dB 0.2545→0.2495; neither is calibrated FP/min. Correct/wrong postD prior deltas in native/orbit nearly zero (all relevant SDR CIs contain zero). No semantic-trigger claim. The math-only panel is not a real holdout.

### Reproduce
In isolated research checkout, construct a **new** ignored pinned source worktree with exact LF bytes, not changing the original checkout:
    git -c core.autocrlf=false -c core.eol=lf worktree add --detach <fresh-pinned-repo> fe16c5b1f9b0c1a5b098466f8ed67589d83eb615
Check all 110 source bytes against code/PINNED_SRC.json. Set B2A_PINNED_REPO to that verified directory for portable test.
    python -X utf8 -B code/test_b2_phase.py
    python -X utf8 -B code/test_integration_mock.py
    python -X utf8 -B code/b2_phase.py --mode ordinary --repo <pinned-repo> --data <canonical-SoundOnly-data> --model <C1_600.pt> --model-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --out <fresh-private-ordinary> --device cuda --batch 8
    python -X utf8 -B code/b2_phase.py --mode synthetic --repo <pinned-repo> --model <C1_600.pt> --model-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --out <fresh-private-synthetic> --device cuda --batch 8
Check idle GPU and run sequentially; use canonical inputs and compare receipt hashes (no private files distributed). Original input package SHA b9f5a8c5d8925272a4eb22c891e395dbee7ceb6a9c0ffc4e53777e7fd6380c4b. Actual aggregates and COMPLETE receipts copied byte-for-byte. Output private CSV retention: original G5 isolated run only; their hashes/counts remain in receipts. This report does not claim a new model, training, superiority, independent acceptance, or production pass. Paired consistency training is a separate potential preregistered experiment, requiring separate decision and safety gates.
