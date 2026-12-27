# B12 — actual matched CAL27 frozen C1 vs original exp11c

**Both exact guarded screens and comparison COMPLETE, no model adopted.** G5 RTX4060, pinned source fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, exact historical C1_600 SHA703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 and public exp11c SHA621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56, Torch2.11.0+cu130. No optimizer, E6 or official future train/confirm WAV bodies. SpeechOcean762/OpenSLR101 CC BY4.0 native Mandarin readers of English, already acquired frozen CAL selection; real speech foreground but injected procedural nonmusic mathematical events, not real environmental recognition/evidence or speech meaning recovery.

## Engineering and denominator

Private transfer 27 exact selected WAVs/30 entries, one per CAL speaker; selection, raw/Git/PCM/sample checks and fresh stage+verify pass, harness24/24 tests. Both runs passed all exact source/case/raw/D/negative/template/metric identity joins and aggregate recomputation; D baseline and unique negative D identical across both models. C1 actual23.297 s, exp11c15.625 s, hard600s each, GPU idle beforehand and after. Fixed activity/QC 17/27 eligible, 10 exclusions/no replacements; 68 matched cases, 272 pair-method/domain rows and68 unique negative rows/model incl. D. **17 unique actual speech target seconds and17 artificial proxy seconds**, not detector FP/min. Prompt-nonshared subset16 speakers, not cross-corpus person/prompt disjoint proof.

## Actual aggregate results (signed differential gain, ideal1, and local SDR_add dB)

| Carrier/level | D gain | exp11c gain | C1 gain | D SDR_add | exp11c SDR_add | C1 SDR_add |
|---|---:|---:|---:|---:|---:|---:|
| speech -12 | .87761 | .023055 | .012344 | 17.386 | .18406 | .09801 |
| speech -20 | .79033 | .042371 | .028276 | 13.081 | .35381 | .19975 |
| proxy -12 | .93655 | .164983 | .024362 | 22.905 | .00999 | .14961 |
| proxy -20 | .90908 | .214340 | .052710 | 20.840 | -1.19475 | .13790 |

D retains event evidence but also strong foreground, not a noise-only output. Both learned models suppress most of that evidence on actual speech. C1 speech gdiff delta at -12 -0.010711 (crossed CI [-.020356,-.002892]); at -20 -.014096 (CI includes0). Proxy gdiff decreases both strata crossed CI negative; SDR improvements not sufficient, crossed CI includes0. Template-specific abs(gminus)>.10: speech0/34 each for both; proxy exp11c1/34 and2/34 vs C1 zero. Not a detector false-positive rate or semantic hallucination measurement.

Speech clean worst sliding20ms exp11c -36.086 vs C1 -30.650 dBFS; worst paired change +28.142 dB, mean p95 +.938. Proxy worst -17.197 to -29.442, but paired worst +15.285 and mean p95 -6.8295. Quiet output alone not useful restoration. Sparse clustered CAL-only uncertainty descriptive, no independent confirmation, real environmental label, production or practical quality claim.

## Publication and reproduction

Exact guarded harness and original prereg. Actual PLAN, COMPLETE, GUARDED_COMPLETE, paired comparison byte-identical. AGGREGATE_PUBLIC omits only source-receipt hash map; all remaining numerical/scalar data unchanged. Original aggregate hash preserved in provenance; original COMPLETE refers to immutable original private aggregate, not sanitized derivative. Owner-private rows, source receipts and selection/identity retained separately (no WAV/weights in report archives). No original corpus audio/identity map public. See harness README for reproduction using exact authorized CAL-only archive and fresh outputs. No further fitting, source selection or E6. Guarded comparison SHA7c3ef6f39def52060ed88eec830e2ec47b37150bc8c26a3b6a5d972d435cbbb4.
