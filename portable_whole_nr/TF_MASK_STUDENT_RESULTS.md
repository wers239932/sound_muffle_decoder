# B102: direct TF-mask student (rejected, historical grouped pilot)

The inverse target is the entire original waveform, given one denoised recording and the **NoiseReduce family only**. The reference is used at fit/evaluation, never served at inference. Primary error equals 100×||rms(X) Z/rms(Z) − X||/||X||. It removes a simple level change from scoring; raw waveform error, SI-SDR and level are secondary.

## Hypothesis and design

B101 exact teacher-mask diagnostic revealed a 4.74pp paired full-native improvement over its expanded oracle global dictionary, suggesting actual mask estimation might help. A CNN with 2,643 parameters and a 1×1 logistic baseline with 27 parameters estimate the full native NoiseReduce v3.0.3 soft mask using features from Y and fixed hypothetical 1024 STFT paths. A branch/geometry auxiliary target is trained; true branch is not given at inference. A non-learned comparison estimates the mask from the frozen B83 prior. The inverse uses a regularized overlap-add solve around that prior; a positive 0.02 mask floor and ridge .0075 prevent unbounded gain. Fit runs eight fixed epochs. In each of four historical source-disjoint folds the B83 reference was fit and calibrated separately on that fold, and the CNN/logit/approximate hypothesis correction was accepted only if calibration median benefit ≥0.5pp and harms ≤25%. The blend grid was 0,.25,.5,.75,1. Zero means return prior; test data are never used to pick the blend.

912 views over the existing 228 real speech/nonmusic recorded-stem TRAIN scenes were feature-extracted. Final historical out-of-fold union: 168 base scenes, 672 views, 129 reader groups, 118 recorded-source or clean-utterance groups. Of the 672, 336 were full native default geometry (168 stationary and 168 nonstationary) and 336 were hidden partial settings. This is grouped internal CV, not an independent external holdout. No previous independent TEST/AMI corpus was touched.

## Results

| Subset | Y | Frozen fold-specific B83 | CNN unshrunk | Logit unshrunk | Inferred mask unshrunk |
|---|---:|---:|---:|---:|---:|
| All 672 | 45.10 | 18.91 | 23.55 | 30.24 | 23.45 |
| Full native 336 | 53.01 | 26.62 | 26.64 | 38.43 | 23.84 |
| Full stationary 168 | 62.39 | 36.82 | 38.04 | 48.38 | 33.37 |
| Full nonstationary 168 | 44.31 | 17.99 | 16.72 | 29.39 | 17.11 |
| Partial 336 | 34.37 | 14.15 | 22.68 | 21.19 | 23.21 |

Values are median equal-RMS shape error percent; lower better. Medians are descriptive, not pair-differences. On full-native views, CNN paired median reduction vs B83 = −0.64pp (crossed bootstrap 95% interval [−1.62,−0.03]), inferred mask +1.24pp [0.56,2.07]. Teacher-mask energy-weighted MAE: CNN .0497, simple logit .1360, inferred prior .0479. The CNN full-vs-partial classification accuracy on full-native was .884; stationary/NS accuracy among full only .494. Better mask fidelity does not necessarily identify the original waveform.

All four calibration folds selected λ=0 for all three corrections, so no new correction advanced. 201/336 full-native unshrunk CNN views had worse shape than the fold-specific B83 prior. The safe CAL variants equal the prior: no new gain, no additional harms. Unshrunk full CNN improves level MAE (2.54dB vs prior 3.24dB) but does not improve the primary shape metric; do not misinterpret level recovery as waveform recovery. No external NEW TEST was opened for the rejected mask student.

Hardware: NVIDIA GeForce RTX 4060 Laptop GPU, peak allocated CUDA memory 319.9 MiB. Timed fit/cal/OOF evaluation 227.96s (feature cache preprocessing excluded). No weights, per-scene results, recordings, identifiers or source hashes are published; see frozen aggregate JSON. This negative result is not a proof that every direct mask predictor fails. It rules out these particular small models and gated implementation under the tested data/unknown-setting regime, and motivates retaining the existing conservative inverse rather than selecting a lucky test subset.
