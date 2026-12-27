# B13 — actual first six-family recognizer pilot, matched X/Y/F, NO RELEASE

720 real AdamW updates, fixed one seed45 (240 each), 85,045 trainable params, same exact initial state, 240×24 frozen balanced order and LR schedule, WD .0002 fixed prereg, no dev selection or extension. CUDA deterministic dry passes all three (two batch repeats each bitwise). All 12 checkpoint and optimizer/scheduler step counts independently CPU weights-only verified, matched order/LR/RNG digests and initial state preserved. Final-only viewed-development evaluation once. No E6, no independent real/OOD confirmation; no raw N/S at classifier inference, C1 exact frozen historical parent for Y/F. X is processed input target; Y is C1 output, F fusion; C1 sees preceding context so not a pure causal X/Y modality contrast. C1 historically pre-trained on canonical train including CAL examples; classifier fit/CAL grouping does not imply independent full-pipeline CAL.

## Fixed support
fit962/CAL138/drop500, source234/62, creators173/42, speakers240/53, each overlap0. Viewed dev200, strict creator-excluded143, all six families qualified; canonical train353/val91 physical sources, speaker overlap0 and full val creator overlap15, conservatively excluded from strict. Fine11 labels supported in fit/CAL; strict evaluable6 keyboard_typing clock_tick mouse_click glass_breaking engine wind. No label unsupported claimed. Metadata v1/v1a engineering STOPs preserved; exact v1b corrected known hash literal and known LibriSpeech prefix identity, no changed split/minima/order. R0 WD prereg mismatch found before execution; R1 literal corrected before any optimizer.

## Actual result
| Arm | full accuracy | full macroF1 | strict accuracy | strict macroF1 | strict source-equal F1 | strict top2 |
|---|---:|---:|---:|---:|---:|---:|
| X | .475 | .418 | .4965 | .41975 | .40791 | .72727 |
| Y | .415 | .327 | .43357 | .32148 | .33601 | .69930 |
| F | .530 | .459 | .55245 | .47324 | .47592 | .73427 |

Strict F-X source-equal macroF1 delta+.06801, source95%[-.04308,.16911], crossed95%[-.10919,.23315]; practical_gain_signal=false. Y-X -.07190 (strict), CI includes0. Fusion is a descriptive candidate only, not proven improvement. Strict noise-vs-none AUROC X/Y/F .829/.839/.857; uncalibrated argmax clean false-type fractions .35/.375/.35, not FP/min. Fine strict56 rows (six supported labels) top1 .26786/.42857/.44643, top2 .51786/.60714/.66071; fine confidence_claim=false.

**CAL threshold NO_calibrated_threshold for every arm** (locked row/source-equal precision/coverage guards). Abstain all, no calibrated probabilities / no release classification. Do not present argmax confidence as reliable. Neither almost-always recognition nor audible restoration demonstrated; B13 classifier does not restore waveform.

Private owner archive includes all twelve exact optimizer/checkpoint .pt files, histories, CAL and dev metric rows, split/order/feature index private; no raw dataset/audio or feature arrays. Never publish it. Public aggregate/result histories contain only numeric statistics, class-support names and hash provenance; only PLAN_PRE absolute paths redacted and original SHA retained. Public aggregate and actual COMPLETE original bytes; no private per-row logits/IDs. Exact final AGGREGATE SHA249fface28bea6a9c1481dd2221e5fa02a43f26073a0a8f412117a065d5feb1e, COMPLETE7ee50cee3a707be616a06b5d0d5b117ccfd2eb3286941ac38b28181e4d253949.
