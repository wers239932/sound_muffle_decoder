# B102 — prospective real-stem cohort & modest Y-only expert gate

## New independent data

The prior direct-mask experiment showed reliable improvement in quietly recorded but not all conditions. The following prospective data expansion addresses the previous lack of untouched donors, not optimization of previously opened OOF. Official public LibriSpeech OpenSLR SLR12 (CC BY4.0, recorded public-domain LibriVox readings, https://www.openslr.org/12/ ; official namespace https://huggingface.co/datasets/openslr/librispeech_asr, documented rows https://huggingface.co/docs/dataset-viewer/rows, config clean/split train.360). ESC-50 official registry https://github.com/karolpiczak/ESC-50/blob/master/LICENSE; individual source license class CC0 or CC-BY verified via original registry, collection CC BY-NC3.0. Environmental/mechanical nonmusic categories and title flags, fixed conservative offline content screen on all clips. Reject every held source without replacements. No generated sound, protected music, or private conversations; not a human auditory proof of absence. 

Source metadata exclusions union old 1800 + ALL previously reserved B93/B99 (held/fail included): 371 readers, 520 physical background source IDs, 375 creators. 74 eligible new unique noise creators, 47 new readers available by declared metadata selection; lock 14 CAL+14 TEST physical noise creators and 10+10 readers before source audio requests. 21,479,310 source audio transfer bytes, <30,000,000 cap; no archive/replacement. Acquired 12 CAL/13 TEST background clips and all20 reading groups with 2 excerpts each. Fixed content QC held 11 clips: resulting CAL 8 physically distinct background creators and 10 readers; TEST 7 physical creators and 10 readers. Both meet predeclared >=6 per role. Exact zero donor/reader/creator overlap across CAL and TEST and all historical/previous reservations. Only aggregate metadata public.

Real recorded speech and environmental background mixed digitally; six SNR -3,0,+3,+6,+8,+12 per noise physical source, two quiet/medium/normal pre-D level conditions each, deterministic pairing, common peak cap .9. CAL68 =48 noisy/20 clean, TEST61 =42 noisy/19 clean. New TEST actual pre-D RMS [-45.10,-16.98]dBFS. Groups, not 61 independent physical backgrounds: only 7 new physical noise creators. This is a prospective new source cohort, but NOT a physically co-recorded simultaneous room mixture.

## Fixed models and gate

Official native MetricGAN+ 16 kHz frozen, Apache-2.0 (pinned a196ce26b3bdace6fa1d819017584bdbcce462a8, SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8). Frozen full V1, old V1/V2 router, B94 mixed+1 and B101 direct ridge/CNN. No new CNN or decoder training. Prior independent old CAL81 only: choose direct expert by predeclared noisy R_eq minus severe harm penalty (CNN score .27317, ridge .17953, so CNN fixed), fit compact Y-only gate (8 features: prior V1 amplitude guess, forward discrepancies both, their difference, candidate disagreement, crest/spectral features). New CAL68 only pooled empirical risk residual quantiles. If neither predicted conservative utility positive, identity; otherwise conservative V1 vs direct choice. Freeze all gate choices before first TEST model inference. State SHA256 954981e17b7b667c27663edb97b87260e2b4f2359af371d0a6f148aae497f9d1; no state included in public artifacts. FIT prior CAL + independent CAL risk 113.2s, TEST 50.5s single CPU thread. No TEST tuning. 

## Same-RMS shape test: real new donors, n42 noisy

Metric e(Z)=||rms(X)/rms(Z)*Z−X||₂/||X||₂, positive scalar only evaluation, same-RMS shape output in deployed methods preserves observed RMS(Y), not true recording level. Median corrected squared error fraction by scene 1−e(Z)^2/e(Y)^2; marginal medians of e need not order identically. Severe harm if this fraction <−.10.

| Method | Median e(Z) % | Corrected squared error % | SI-SDR Δ dB | Severe | Better shape count |
|---|---:|---:|---:|---:|---:|
| Y | 73.67 | 0 | 0 | 0 | 0 |
| V1 | 64.81 | 28.53 | +2.42 | 4 | 36 |
| Old V1/V2 router | 61.88 | 28.53 | +2.28 | 0 | 34 |
| B94 mixed+1 | 59.46 | 33.19 | +2.66 | 1 | 40 |
| B101 direct ridge | 59.91 | 28.74 | +2.08 | 2 | 37 |
| B101 direct CNN | 59.03 | 34.69 | +2.70 | 0 | 41 |
| New gate | 59.68 | 33.93 | +2.80 | 0 | 42 |

New gate chooses V1 27/42 and CNN 15/42 (identity 0). Paired corrected squared gain versus B94 mixed+1 +1.46pp [−3.67,+6.40] crossed clustered interval; versus old router 0pp [0,+11.55]; versus frozen CNN 0pp [0,+8.78]; not demonstrated general superiority, fails ≥3pp and positive interval. Gate vs V1 paired median 0pp because V1 selected for most medium/normal, but removes 4 loudness-shifted severe failures. Raw level-dependent RRMS 180.4→169.8%, level MAE8.15dB; same-RMS improvement not absolute level reconstruction. 

## Quiet and controls

Quiet14: Y83.0%, V1 78.5% with 4 severe harms/8 improve; old router71.3% with 0 severe/9 improve; B94 mixed1 68.6% 13 improve/0 severe; direct CNN65.3% 14 improve/0 severe; new gate67.2% 14 improve/0 severe. New gate routes CNN12/14 and V1 2/14. Median paired squared shape gain vs V1 +29.6pp [0,+52.6], useful practical quiet-harm reduction; insufficient proof against stronger B94 or direct CNN. Medium14: V1 48.6%, new gate48.6%, V1 chosen12/14; normal14: V1 56.1%, new gate56.1%, V1 chosen13/14, no severe. SNR3..8 n21: Y72.5%, V1/New gate59.4%, B94 56.7%, CNN57.7%; gate 21/21 improves, 0 severe. 

Clean19: Y44.7%, V1 30.4% with 4 severe, old router35.6%/0, B94 34.2%/0, direct ridge46.2%/10 severe, direct CNN38.7%/5, gate30.4%/2. New gate does NOT uniformly improve safety over strongest old router or B94. Frozen direct model transferred well to new noisy donors but harms clean controls, do not globally replace established model.

Overall, successful generation of independent prospective evaluation, confirms direct TF mask as useful quiet specialist and modest routing behavior. No proof of global improvement or true absolute level. Keep old production model unchanged; no tuning on this TEST. 

All public files are code, official model/licensing pointers, protocol and numerical aggregates. No private donor information, source audio, manifest fingerprints, learned inverse states, model binaries, calibration thresholds or data. Reproduction: use frozen compatible V1 and direct estimator trained on authorized, independently grouped FIT/CAL only; use prospective_gate_core.Gate on prior CAL Y features and scores, then disjoint new CAL for pooled lower quantile residuals, freeze and run one unseen TEST. See B102_PROSPECTIVE_PRE.md. 
