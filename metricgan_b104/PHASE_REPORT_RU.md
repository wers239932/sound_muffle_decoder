# B104 — headroom for bounded phase-aware inverse TF masks

The native MetricGAN+ applies a learned log-amplitude mask while retaining input phase within each STFT frame before overlap-add. Observed reanalysis phase may have shifted because of consistency. We tested whether explicitly correcting complex phase could materially expand attainable whole-mixture shape recovery beyond an amplitude-only mask.

Frozen official 16kHz MetricGAN+ checkpoint, Apache-2.0, revision a196ce26b3bdace6fa1d819017584bdbcce462a8, checkpoint SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8. Native peak normalization and suppression unmodified. Old authorized recorded nonmusical mixtures only. B73 fold3 FIT subset, 12 noisy/4 speech-only, fixed native, quieter and normal pre-D input levels. No old/new TEST, AMI, OPEN_DEV, VAL34, B94/B99/B102 access. No training, CAL waveform or OOF reading occurred after oracle gate failed. No public audio or data. 

Oracle-only diagnostic: normalize original X and observed Y by RMS, STFT. Initial amplitude oracle positive projection Re(X conj(Y))/(|Y|²+floor²), gain bound [.25,12], with magnitude-ratio teacher comparator. Initial complex projection X conj(Y)/( |Y|² +floor²), same gain bound, phase restricted ±π/2. Both refinement variants use four identical half-step WOLA residual projections against true X; amplitude restricted to real positive gain; complex restricted magnitude and phase. Both produce time waveform and compare shape using **positive same-RMS equalization only for scoring**. True X is unavailable in real inference; oracle is attainable representation headroom, not measured decoder performance or proof of unique inverse. 

Noisy median equal-RMS relative errors and paired corrected square fraction:

| Oracle (known X) | e(Z), % | Median squared waveform correction vs Y, % |
|---|---:|---:|
| Y | 80.65 | 0 |
| Amplitude magnitude teacher initial | 31.10 | 83.68 |
| Amplitude projection initial | 30.97 | 84.01 |
| Complex projection initial | 29.52 | 85.74 |
| Amplitude 4 residual steps | 30.27 | 84.90 |
| Complex 4 residual steps | 29.19 | 86.38 |

Pairwise refined complex vs refined amplitude: +1.40pp [1.16,2.22] median corrected same-RMS squared error; error reduction median 1.58pp [0.76,2.35]. Paired SI-SDR benefit +0.499dB [.245,1.453], with true phase available only at diagnostic. Small real representation headroom, below predeclared 3pp noisy gate even using known X. Clean n4 oracle e amplitude 5.09%, complex 3.83% (tiny sample, not generalization). No severe oracle harms; these candidates are reference-dependent, not deployable. CPU diagnostic ~3 seconds.

**STOP before learning a new complex head.** The proposed paired tiny amplitude and phase models were not trained, scored on CAL, or exposed to OOF. Do not consider oracle output a restoration algorithm. The largest known recoverable headroom is still estimating the correct amplitude correction (B101 true amplitude oracle much stronger than blind trained direct masks), not a missing unrestricted phase degree of freedom. This experiment bounds only the specified regularized gain/phase and fixed refinements, not all possible representations or oracle solvers. 

Public source phase_core.py contains the completed oracle and untrained proposed phase head/target functions for reproducibility. Use prior public direct_core.py, metricgan_core.py, metricgan_shape_core.py and pinned official checkpoint on your own authorized real nonmusical data. No learned state, no recording, no author or donor identifiers, no source manifest, no opaque checkpoint binary distributed.
