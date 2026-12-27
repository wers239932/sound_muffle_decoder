# Whole-recording findings beyond the frozen stationary prototype

The deployed `inverse_nr.py` in this package is the earlier frozen B80 stationary-hypothesis model. Later experiments below support the science; no B82/B83 model weights or corpus are published. See [ADVANCED_AGGREGATES.json](ADVANCED_AGGREGATES.json) for source-group intervals, failures and the full comparator tables, and [ONE_KNOB_DIAGNOSTIC.md](ONE_KNOB_DIAGNOSTIC.md) for a runnable, no-model limit experiment.

### B81: same reported family, different operators

The nonstationary branch of native NoiseReduce was independently reproduced, including actual endpoint handling, time-smoothed spectrum, sigmoid and gain floor. On 40 real TRAIN sources, median relative error with variable strength, time constant and sigmoid slope was 61.2% for observing the processed file, 37.3% with the oracle best scalar, 32.8% for a fixed nonstationary assumption, and 3.4% given all actual controls. The latter is a mechanism check, not deployable accuracy.

### B82: try both branches from one resulting WAV

Four pre-existing source-group folds on the real training pool, 544 eligible source scenes, 225 readers and 119 physical background recordings. Each scene had both variants with different secret settings. Among 1,088 *observations*, error fell from 58.8% for observing the file to 26.4% using probability-weighted branch estimates, or 25.2% for cautious shrink. Always using the nonstationary candidate gave 24.8%. The paired SDR advantage of using both over simply applying the latter was +0.15 dB [−0.33, 0.49], and mode recognition balanced accuracy only 63.2%. Do not treat classification as the goal.

### B83: target the correction itself

A fresh seed was used on the same old development corpus and fixed source folds, not the B80 final panel. Let `d_j=z_j−Y` be 12 possible corrections obtained by assuming different physical operators/settings. Compute their Gram matrix from Y. Train a predictor of the missing waveform's projections onto those directions; solve a small convex constrained quadratic instead of trying to recover exact settings. At inference no original, gain, masks, modes or true projections are available.

| Method | Median waveform error | Files worse than Y / 1,088 |
| --- | ---: | ---: |
| Observe Y | 59.1% | 0 |
| Trained scalar boost | 43.4% | 162 |
| Best scalar chosen from the original (oracle) | 34.1% | 0 |
| B82 re-fitted parametric blend | 25.0% | 164 |
| Fixed nonstationary hypothesis, inferred controls | 25.0% | 103 |
| One NS direction, infer correction size | 24.5% | 63 |
| Direct correction with 12 directions | 23.3% | 65 |
| Cautious direct correction | 23.9% | 59 |
| Correct projections supplied (oracle) | 3.46% | 0 |

Paired ordinary SDR change for the direct method: +7.83 dB [6.94, 8.58] versus Y; +3.48 dB [2.74, 4.22] versus the oracle scalar; +0.17 dB [0.10, 0.25] versus a single trained direction. Compared with the B82 parametric blend it was −0.72 dB [−1.23, +0.11] despite the direct method's lower *separate* median waveform error; paired medians are not differences of medians. A claim of broad superiority over all B82 alternatives is not justified. The practical gain is fewer harmful corrections. The new-geometry error was 55.4% for Y, 34.8% for B82, 27.8% for direct correction.

With a threshold intended to cap worsening at 5% on CAL, 495/1,088 observations were accepted and 26/495 worsened. At new geometry 8/66 accepted results worsened. A policy that leaves rejected files intact had 46.0% median error on **all** observations. Reporting only accuracy among accepted files would be misleading. Four-fold groups do not replace a future independent corpus of physical calls.

### B84 / B85: exact input identification is impossible in general

Two different permitted inputs can have the same output when a nonzero setting is unknown. B84 first tested integer output codes with a specified quantization convention; B85 checks an actual standard 16-bit WAV, with one control unknown and every byte of the full output re-tested through the native library. The [self-contained diagnostic](verify_one_knob.py) only outputs numbers and hashes. The first input is an actual controlled recording, the second a **constructed** alternative, not an independently captured real event. This worst-case result and successful statistical approximation are consistent.