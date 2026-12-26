# B2c — phase-consistency A/B, фактическое обучение и зарегистрированный NO-GO

**180 optimizer updates completed, seed45 A90/B90. STOP: 2 catastrophic gate failures. Seed46 не запускался, шаги >90 не запускались. Ни одна модель не принимается.** Данные development reused, математический synthetic panel, no E6/independent acceptance/production.

## Что именно проверяли
Stock C1@600 (single_gru base_ch14, 171043 parameters), pinned public source fe16c5b1f9b0c1a5b098466f8ed67589d83eb615 (110/110 exact LF source SHA), same canonical 1600 train/200 val metadata, source-disjoint ordinary panel 91 noisy physical FS clusters + 8 clean speakers, frozen evaluator SHA703e9db005e216f0cc7a8bbe986df0870e366bfcf5f079a475dd3b3d8ae01f84. A/B same seed45 schedule, weights, data/order/RNG, 8 views/step (3 phase pairs+2 native anchors), supervised unchanged legacy objective. B alone adds .05 normalized Huber on aligned waveform core; deterministic aux no stock output change. New exact runtime adapter is an engineering equivalence correction, not a model/loss redesign. Two seeds planned but catastrophic stop after seed45 is predeclared. Quality, not runtime, is criterion.

## Engineering history (all pre-training; 0 optimizer updates)
- V1 initial parent COMPLETE receipt c811df539265e3c9b72d3714e14c0e833f4717b8dc4c56c13cb53b483705b85d, plan735de52cb21458047aebe407eadc8f40dd35d969f36eef2562c9d0b5432ebd44. First dry base gradient failed PyTorch 2.11 strict deterministic reflection_pad1d_backward_out_cuda; no GRADIENT_READY or optimizer.
- V2 split-branch explicit reflection, CPU primitive PASS but stock full input gradient failed absolute predeclared tolerance: maxabs1.14440918e−5 >1e−6, relL2 1.16951877e−7. No v2 INIT/updates. No tolerance relaxed.
- Separate reflection diagnosis reproduced V2 failure exactly: seed194563 worst ref −46.01285934, candidate −46.01284790, 3ULP; 217 >1e−6. Independent seed194579×.2 worst 18.83276749→18.83277702, 5ULP and maxabs9.536743e−6, rel2.376729e−7; 9873 >1e−6. Original v2 base gradient parameter gates also fail. Stock repeat and new single-node adjoint (same reflection mathematics) exact 80/80 base+aux gradient entries both cases, zero abs/relative/ULP. CPU diagnostic report5f86a4a..., receipt5e3ce420...; no optimizer. CUDA custom diagnostic then failed aux eval-mode cuDNN RNN backward (requires training-mode reserve), no GPU diagnostic COMPLETE.
- Narrow GRU reserve diagnostic: only 4 verified leaf GRUs (56→28, single layer, bidirectional, internal dropout0) training flags enabled; other 51 modules eval, BN/buffers and CPU/CUDA RNG unchanged; flag restoration. Stock eval vs stock GRU flags vs custom+GRU no_grad and grad-enabled exact waveform, complex and logmag bytes on both independent cases. CPU stock↔candidate full 80/80 gradients exact and strict CUDA repeat 80/80 exact base+aux, zero maxabs/rel/ULP. Report4e82950c..., COMPLETE63d30075..., no training authorization by diagnostic alone.
- V3 full parity: CPU reflect/FFT/input VJP at16000 and32000 exact, full model stock↔candidate CPU base and aux 80/80 exact incl 36 buffers/RNG; strict CUDA repeat all exact. Frozen stock↔adapter 12 fixed canonical development scenes (first2 metadata rows/group)×17 views=204, exact maximum error0, synthetic frozen exact. Existing parent baseline reused unchanged. PARITY_READY9392b51b..., report6b1bd810.... Every training auxiliary call validates exact stock eval reference vs reserve output. Strict determinism true, CUDA13.0 + Torch2.11.0+cu130, cuDNN enabled91900, TF32 off. No fallback or thresholds adjusted.

Dry gate v3: new plan58e7d63cca48a79057489d3a851f7f5b03b0bdbb953f60aa49f73076cb122f0e, identical original arrays/seed orders, 16/16 nonzero each seed. Weighted gradient median .02033430 (seed45), .02022081 (seed46), p95 .06476443/.11402391, within fixed .005–.20 median, 32/32 finite. GRADIENT_READY d57e5446..., raw reporta3ade2a3..., aggregate supplied without per-batch hashes/rows.

## Actual experiment outcome
A/B resumed paired25/50/75/90. All 8 immutable original checkpoint hashes/receipts validated after each block, plus stock inference exports at90. A/B 90 steps each =180 updates. Actual block times 19.69/20.20/19.70/17.19s; readback complete. A90/B90 frozen evaluation all 200 geometry/3400 ordinary offset/768 fresh synthetic signed/192 clean-after rows; paired identities matched; only aggregates here.

| metric | parent | A90 | B90 | B improvement vs A |
|---|---:|---:|---:|---:|
| grid D | .114556 | .122336 | .117940 | 3.59% (required25%) |
| cross | .133606 | .144300 | .139223 | 3.52% (required20%) |
| spread | .086277 | .095523 | .092021 | 3.67% (required20%) |
| same | .019051 | .021964 | .021283 | no-inflation guard passed |

Paired equal physical-source mean B−A D=−.0043965, CI95[−.0055852,−.0032819], a small exploratory change, not sufficient; B remains worse than parent on grid metrics. Native noisy SDR B−A −.02746dB (CI lower −.04318), vs parent +.16599dB (CI lower +.08384); relative N−.30548pp/+1.01780pp, S−.07281pp/+.23103pp, gain error+.00463/−.01879 respectively, all these native guards pass. Average improvement cannot override safety.

### Catastrophic STOP (2/198 checks failed)
- A vs parent ordinary-clean worst paired sliding +10.586675dB, limit +6dB.
- B vs parent ordinary-clean worst paired sliding +10.106238dB, limit +6dB.
The deterioration affects both A and B. No conclusion that consistency alone caused it. Native B vs parent +8.672685dB; worst allphase +10.106238. Gate no_go externally verified and registered with exit2 as specified. Registered receipt9ada9077..., raw GATE6dab9e95...; no seed46/step>90.

### All nine intermediate full-screen failures (9/369; not used for checkpoint selection)
1. phase_delta_norm_relative: 0.117939887 vs limit 0.0917522908.
2. cross_norm_relative: 0.139223048 vs limit 0.115440057.
3. spread_norm_relative: 0.0920208195 vs limit 0.0764180346.
4. ordinary_clean_native_worst_sliding_vs_parent: 8.67268513 vs limit 1.
5. ordinary_clean_allphase_worst_sliding_vs_parent: 10.1062381 vs limit 1.
6. clean_after_native_worst_sliding_vs_parent: 1.53455841 vs limit 1.
7. clean_after_allphase_worst_sliding_vs_parent: 1.58379361 vs limit 1.
8. synth_null:raw_chain_true:first:-12:2048:vs_parent: 0.0100561879 vs limit 0.01.
9. synth_null:postD_common_true:first:-12:2048:vs_parent: 0.0100561879 vs limit 0.01.
All other 360 intermediate checks passed, 196/198 catastrophic checks passed; one catastrophic failure suffices to stop. No final180 report because protocol stopped at90. No new checkpoint selection. Gradient equivalence is a verified engineering result, not a quality validation.

## Reproduction / provenance
The five versioned input packages in code/ contain each original runnable code/README/test suite, except three test_b2c.py copies replace a hardcoded computer-only fixture path with B2C_PINNED_REPO (test harness only, runtime code untouched). Input manifests refer to exact historical package bytes; hashes for published portable test copies are separately recorded. On another computer create isolated detached pinned worktree using git -c core.autocrlf=false -c core.eol=lf worktree add --detach <fresh-pinned-repo> fe16c5b1f9b0c1a5b098466f8ed67589d83eb615; set B2C_PINNED_REPO to that directory for portable tests. Original 110 SHA guards remain strict. Follow each version's README for diagnostic commands; v3 only with exact historical raw receipts and paths, original parent and canonical authorized data. Public proof includes original hashes and sanitized copies, not substitutes for raw path-bearing receipt SHA; historical raw receipts retained locally. Read ORIGINAL_FILE_EVIDENCE.json to distinguish exact byte copies, redaction, and aggregate-only. Do not point trainer at redacted files or restart NO_GO training; reproduction is historical, prereg gate remains binding. DATA/audio/per-scene CSV, orders, model weights and private paths are omitted publicly. Checkpoint hashes and separate private owner archive supply durability. All 369 intermediate and198 catastrophic numerical guard outcomes present in v3/gate/GATE.json, complete aggregate stock evaluator outputs in v3/evaluation. No E6 or raw music.
