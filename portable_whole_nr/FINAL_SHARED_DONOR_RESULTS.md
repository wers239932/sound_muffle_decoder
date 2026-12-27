# B103: frozen NoiseReduce inverse on the final shared, independently recruited test

## Frozen protocol

One prospective comparison after the B102 direct-mask student was rejected on historical folds and the separate MetricGAN team's model/gate was frozen. This was a TEST only: no fitting, CAL, threshold changes, new B102 student, adaptation, or access to old held-out recordings. Evaluated existing historical B80 and the B83 12-candidate dictionary (four old-fold ensemble), their previously calibrated/reject variants, identity, fixed×2, learned scalar, and reference-only optimal positive scalar.

New donor sources were excluded against the original 1,800-recording inventory and the prior B93/B99 reserve/role manifests before download. Shared cohort: 61 newly prepared 4s mono 16kHz scenes, 42 noisy and 19 clean, 10 independently recruited readers and 7 distinct recorded-noise creator/source groups. No source IDs, file hashes, source data or trained weights are in this report. Original speech and environmental stems are actual recordings combined digitally, not a physical simultaneous recording. Natural source levels include quiet, mid and normal, and speech/background SNR -3,0,+3,+6,+8,+12dB. Sources are licensed read speech and nonmusical environmental recordings; see [LibriSpeech / OpenSLR](https://www.openslr.org/12/) (CC BY 4.0) and [ESC-50 licensing](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) (collection CC BY-NC 3.0, original selected recordings CC0 or CC BY). Original individual attributions were preserved in the private acquisition manifest, not copied or redistributed as recordings here.

For each exact X on its pre-existing scale, used NoiseReduce 3.0.3:
- literal native full default `reduce_noise(y=x,sr=16000)`, and full stationary via only `stationary=True` (122 primary native views, no artificial weakening);
- two secondary hidden partial views at n_fft512/hop128 with independently drawn attenuation 5–32dB, stationary k .8–2.2, nonstationary tau .4–3s log-uniform, sigmoid slope4–15 and native default 500Hz/50ms smoothing. Seed 1030117, fixed once before new TEST.
- processed native Y encoded PCM16, no separately applied post gain. Exact native branch/strength and X are not available to the inverse. The reference enters only metric calculations. Equal-RMS primary uses positive RMS alignment; raw RRMS, SI-SDR and actual RMS level separately.

There are 244 views but only 61 independent base scenes and seven noise groups. Crossed bootstrap resamples readers and physical noise or clean-utterance scene groups. Intervals are conditional on this modest cohort, not broad proof.

## Primary results (median equal-RMS whole-wave error %, lower is better)

| Subset | Views | Y observed | B80 | B83 direct | B83 cautious |
|---|---:|---:|---:|---:|---:|
| Literal full, both branches | 122 | 50.39 | 32.64 | 25.71 | 25.97 |
| Full default nonstationary | 61 | 41.08 | 25.60 | 18.40 | 18.40 |
| Full stationary | 61 | 58.04 | 39.19 | 35.23 | 35.33 |
| Full default nonstationary, noisy only | 42 | 45.18 | 26.74 | 21.43 | 21.37 |
| Full default nonstationary, speech-only | 19 | 38.14 | 19.79 | 14.27 | 14.26 |
| All partial, randomized settings | 122 | 34.78 | 16.95 | 14.68 | 14.67 |
| All | 244 | 42.40 | 22.26 | 17.60 | 17.74 |

The paired median reduction on the 122 primary full views is B80 +19.36pp [16.42,23.69], B83 direct +23.50pp [21.85,25.71], B83 cautious +23.43pp [21.81,25.52] (crossed bootstrap 95%, 1600 replicates). A scalar alone, even a reference-oracle scalar, leaves equal-RMS shape unchanged.

| Full-native subgroup | n | Y | B83 direct |
|---|---:|---:|---:|
| SNR −3/0 | 28 | 65.08 | 40.42 |
| SNR +3/+6/+8 | 42 | 50.39 | 28.23 |
| SNR +12 | 14 | 48.58 | 22.25 |
| Speech-only | 38 | 41.50 | 18.08 |

Primary full-native B83 direct had 0/122 shape harms relative to Y and 0/122 raw harms on this cohort. On the secondary randomized partial settings 12/122 shape harms and 16/122 raw harms remained. This is not a zero-risk guarantee; the confidence-gate pass-through variant trades coverage for safety. B83 single NS20 25.67% ≈ B83 dictionary 25.71% on full pooled, so no claim of significant additional dictionary superiority on this cohort. The practical public B80 model also improved the full shape but had 11/122 harms (cautious 2/122); the historical B83 used here additionally requires its local learned projection state.

Full-native B83 direct raw RRMS 68.73%→36.83%, SI-SDR 5.06→11.58dB, actual level ratio 39.44%→73.90%, actual level MAE 8.31→3.15dB. Residual correction direction median cosine 0.932, correction norm ratio 0.573. These scores indicate incomplete actual scale and waveform recovery; reference equal-RMS evaluation does not make the true absolute level known at inference.

Exact shared 42 noisy X default NS subset had raw RRMS 61.90%→26.61%, level ratio 46.61%→85.67%, equal-RMS 45.18%→21.43%. MetricGAN on the same original waveform has a different native transformation and different initial damage; comparing final residual/error is useful for this fixed setup but cannot isolate algorithm quality from denoiser invertibility.

RTX 4060 Laptop GPU, 57.45s wall for all native renders and frozen inference plus scoring; peak CUDA allocated 278 MiB. No tuning or post-selection on this newly opened TEST. This external replication supports partial whole-waveform correction with the old frozen method in this setting. The full native stationary condition and the loudest mixtures remain difficult. Real-world unknown microphones, channel processing, entirely nulled components and longer recordings remain limitations. B100–B102 alternatives did not pass their preregistered advancement rules; no additional method is promoted from this test.
