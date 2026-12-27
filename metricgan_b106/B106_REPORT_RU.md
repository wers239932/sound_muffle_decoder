# B106 — final prospective capacity validation, full old TRAIN

## Motivation and exact matched protocol

B105 larger positive amplitude mask (19,105 params) vs tiny793 demonstrated +4.48pp paired corrected same-RMS error on a 30-noisy internal grouped OOF; clean controls caution. B104 phase headroom small, no complex training. Here freeze architectures and exact six-epoch objective/optimizer budget, train on identical full old B68 TRAIN672 (404 noisy/268 speech-only). One actual view per old original, balanced native and quiet [-48,-35]/normal [-33,-18]dBFS pre-D gain, peak cap .97, same actual mixture SNR. Independent old CAL81 (46 noisy/35 clean) selects epochs; no newer prior TEST opened, no B93/B99/B102/AMI/OPEN_DEV/VAL34 adaptation. CPU audited native MetricGAN+ exact 16kHz, frozen Apache2.0 pinned a196ce26b3bdace6fa1d819017584bdbcce462a8, checkpoint SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8 . No noise suppression strength change, no new capacity designs. B105 architecture code unchanged; six Y-only features and positive gain [.25,12], known Y phase, angular+teacher loss. 

CPU native feature preparation old FIT/CAL in mmap ~79.7s; standalone GPU torch2.11 training 113.6s, peak reserve558MiB, CPU old CAL risk35.9s; GPU released. Tiny CAL epoch6, noisy corrected squared shape34.50%, 7/81 severe; larger epoch5 38.99%, 6/81 severe. Both immutable model lock SHA ff52a682327ff5fb2612502b54a0f5f36711d45a3fc07f89f6306710b57229d0. Refusal rule predeclared before TEST, risk from Y only = RMS-normalized forward mismatch at old V1 estimated input RMS + .5 correction shape disagreement. Old CAL risk median split: one bin accepted, 41/81 incl22 clean; other40 identity. Before first TEST score final freeze SHA256 a35fbc1a670cfd1b7a115ed695e7e48550bf876e2a09a8846a08462c5cd24977. No TEST thresholds or model choices. Public includes no fitted weights or refusal state/thresholds.

## Final prospective cohort

Official public recorded speech OpenSLR SLR12 CC BY4.0 https://www.openslr.org/12/ ; actual public-domain LibriVox book readings from official namespace https://huggingface.co/datasets/openslr/librispeech_asr train.360 individual rows. ESC-50 original attribution registry https://github.com/karolpiczak/ESC-50/blob/master/LICENSE individual CC0/CC-BY class, collection CC BY-NC3.0; environmental/mechanical nonmusic whitelist, title exclusion, unchanged conservative offline content screening, no generated sources/music/private conversation; no human-certified absence asserted. 

Historical exclusion union old1800 + ALL B93/B99/B102 reserved (including failed or held):391 reader groups,548 physical noise sources,403 creators. 46 eligible new distinct noise creators,48 eligible new readers on predeclared metadata pages. 14+14 TEST-only roles locked before audio. Source transfer 9,260,518 bytes <25,000,000 cap. Acquired12 noise groups+6 reader groups (12 excerpts), some official rows unavailable, no replacements. Fixed safety held4 noise; eligible **8 new independent physical noise creators and6 new readers**, meets predeclared min6. Fresh test60=48 noisy/12 speech-only, six controlled SNR -3/0/+3/+6/+8/+12 per background, two each quiet/medium/normal pre-D RMS modes, actual range [-45.71,-16.12]dBFS, common peak cap .9. Independent source and creator groups, six different SNR/levels of one physical background are repeated views, not independent backgrounds. This is genuinely fresh **digitally combined real recordings**, not a simultaneous physically captured room mixture. New source/test manifest sealed before model score. CPU TEST55.6s one pass. No future re-fit or picking on this test.

## Results (48 noisy)

Same-RMS e(Z)=||rms(X)/rms(Z)*Z−X||/||X|| using positive reference gain for scoring only. Per-scene corrected squared error 1−e(Z)^2/e(Y)^2 and median. All shape-only outputs retain observed RMS, do not know original level. 

| Model | same-RMS e % | median corrected squared error % | SI Δ dB | severe harm | better count |
|---|---:|---:|---:|---:|---:|
| Y | 73.00 | 0 | 0 | 0 | 0 |
| V1 full | 59.26 | 33.23 | +2.64 | 3 | 42 |
| Old V1/V2 router | 58.47 | 37.40 | +3.27 | 0 | 44 |
| B94 mixed+1 | 55.50 | 40.81 | +3.58 | 0 | 48 |
| B101 direct ridge | 59.43 | 28.09 | +2.28 | 6 | — |
| B101 direct CNN | 57.40 | 35.01 | +2.70 | 3 | — |
| B105 small-training larger | 56.34 | 39.96 | +3.17 | 6 | 41 |
| FULL matched tiny | 56.16 | 40.60 | +3.17 | 5 | 43 |
| FULL matched larger | **54.41** | 41.63 | +3.49 | 1 | 45 |
| FULL larger old-CAL refusal | 63.57 | 0.00 | 0.00 | 0 | 20 |

Fresh capacity gain larger vs matched tiny **+1.23pp [−.39,+4.97]** median paired corrected square error; paired RMS-matched error reduction +.65pp [−.19,+3.09], ΔSI +.139dB [−.062,.611]. Fails preregistered ≥3pp + positive group interval. Harms 5→1. Larger vs prior B105 larger +4.03pp [−1.29,+9.22], vs B94 +2.10pp [−4.48,+6.82]; neither confirms superiority. Full larger vs older B101 CNN +7.30pp [1.51,15.32] and vs older ridge +13.12pp [7.95,17.94] in corrected square shape, but differs training volume and prior architecture so not a pure capacity conclusion. Raw RRMS Y154.1→larger137.2%, observed RMS level MAE8.92dB unchanged. Absolute level not recovered.

### Strata and controls
Quiet16 Y80.2→tiny67.1/larger64.7%, harms2→0, B94 64.4%/0. Medium16 Y63.4→tiny44.6/larger45.5%, harms2→1. Normal16 Y70.1→tiny56.2/larger53.4%, harms1→0. Moderate audible SNR+3..+8 n24 Y69.0→tiny47.3/larger47.0%, harm3→0; B94 50.6%, harm0. Paired >0 effects uncertain within strata. 
Clean12: Y29.2%, tiny30.9% (5 severe), larger25.2% (2 severe), earlier B94 18.5% (0 severe), old router18.4% (0 severe). Larger better than tiny clean, but still weaker/less safe than established B94/old router. 
Predeclared old-CAL refusal: accepts 21/48 noisy; 27/48 identity, noisy median correction0%, error63.57%, 0 severe; clean accepts11/12 and 2 severe remain. Too conservative for useful noisy recovery, insufficient clean safety, not promoted.

## Conclusion

B105 internal capacity gain did not establish sizeable prospective improvement vs **matched** tiny on independent donor cohort, despite encouraging larger-model average shape and fewer harms. Old B94 remains safer overall for this evidence (all48 noisy improve, zero severe, zero clean severe). No upgrade/promotion based on the new evaluation. This is a final prospective check, no tuning from observed TEST, no extra architectures. 
The public snapshot contains aggregate outcomes, protocol, B105 architecture source via earlier snapshot, and exact refusal formula (without any fitted threshold state). Local authorized source receipts, data, learned model weights, caches, mask labels, private source IDs and private manifest hashes intentionally not distributed.
