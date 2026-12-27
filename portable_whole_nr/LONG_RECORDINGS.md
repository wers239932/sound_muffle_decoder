# Continuous observed WAV: bounded-memory B80 wrapper and limitations
Use only a real authorized, **nonmusical** speech/environment recording. Do not reconstruct protected music, process private conversations without consent, or mistake an estimated waveform for evidence of the exact original. No microphone, network request or actual audio is in this package. For source licensing and the first external physical tests see [PHYSICAL_AMI_RESULTS.md](PHYSICAL_AMI_RESULTS.md).

## Optional local inference
```text
python restore_long_nr.py observed_nr.wav new_estimate.wav --allow-authorized-speech-household --model authorized_numeric_weights.npz --cal corresponding_calibration.json --mode cautious --device cpu
python -m unittest -v test_long_ola
```
The input is one already NoiseReduce-processed, 16kHz mono WAV; no reference, denoiser controls, mask, source gain, or time offset. The weight array is local and checked against the calibration file; model weights are not distributed here. Input must be at least four seconds. Input/output file paths must differ; the CLI exclusively creates new FLOAT WAV and JSON, never overwriting an existing file. An interrupted run can leave a partial new file without its final JSON. FLOAT may exceed 1; the JSON reports peak and count, no limiter or normalization. Mode full is stronger and can harm more cases. The default cautious setting is shrinkage, not a certificate of improvement. A fixed-size audio buffer streams 4s windows every 2s; the final window ends exactly at the real final sample. Normalize the sin-squared blend only on the **outputs**, never window or rescale Y before inference. Four and 16 seconds were externally investigated; this is not evidence of hour-long call, unknown codec or AGC performance.

## B90: real 16s native context (secondary, same previous participants)
An official bounded CC BY 4.0 AMI scenario extension recovered 16s enclosing **38 of the same 40** prior centers, in all 5 teams/3 fixed sites; 2 transport failures. A single actual noisereduce 3.0.3 call processed each entire 16s recording at default full nonstationary or stationary=True with all other defaults. The 4s center's PCM input was bit-identical to the independent B86 study. Constant unknown post-gain per scene/mode; scored against unmodified physical gX at the same sample indices. A separate isolated 4s native run is a comparator, NOT the continuous test. Same unmodified B80/B83 estimators, not retuned. Primary waveform error is scored on the middle 4s; fixed artificial algorithm-seam diagnostics use three interior boundaries at 4/8/12s. There were 38 recordings x2 modes, not 76 independent recordings.
| Central relative RMS error, median | Stationary, full | Literal native default, nonstationary | Pooled |
|---|---:|---:|---:|
| Continuous 16s denoiser Y | 84.0% | 85.4% | 84.3% |
| Best scalar given the true reference (not deployable) | 64.4% | 66.7% | 66.1% |
| B80 full, hard chunk joins | 54.0% | 58.7% | 56.3% |
| B80 full, overlapping | 53.7% | 59.7% | 57.0% |
| B80 cautious, overlapping | 62.6% | 67.0% | 64.6% |
| B83 cautious, overlapping, research only | 64.4% | 66.6% | 65.4% |
Pooled B80 full with overlap improved paired SDR by 3.23dB vs Y, 0.87dB over the reference-tuned scalar; harmed 3/76. B80 cautious improved 2.12dB vs Y, -0.07dB vs oracle scalar, harmed 0/76; do not confuse a finite sample with a guarantee. B83 cautious was -0.18dB vs oracle scalar here. On actual nonstationary defaults, isolated 4s B80 full had 37.1% RMS error; continuous native context raised this to 59.7% even though the underlying center samples were identical. Native observed wave itself moved 44.6% in RMS relative to the isolated output.
**Overlapping is a boundary decision, not another restoration gain.** Compared with hard joins, the pooled paired SDR change was -0.026dB for B80 full (fixed-site grouped bootstrap spans zero). Its median spurious jump at the joins fell from .220 to .116 of local true RMS; this numerical discontinuity is not a listening-test score. Reference lag peaked at zero for every reported central observation/method; no oracle alignment was used. Identity stitching preserved every sample on these observations. Real physical sources are quiet: in the preceding true-default 4s audit, median gX RMS was -56.5dBFS and Y -66.2dBFS (16.1 PCM16 least-significant bits RMS). Noise-sensitivity findings do not directly generalize to louder inputs.

## B89: negative family-only test retained
An explicit 1024 FFT full-stationary fixed-mask ridge projection around B80 used an estimated mask from the prior, not the true source. A native-forward, overlap inverse, and adjoint parity check passed. On previously examined, source-separated development groups with newly applied native settings (81 CAL, 113 OPEN_DEV), ST/full error moved 50.5% to 39.3% if that operating hypothesis actually held; a diagnostic unavailable true mask reached 29.2%. The same unconditional extra step worsened NS/full 28.9% to 71.2%. A prespecified family-only router calibrated all three correction amplitudes to zero. No deployable gain over B80 and no release of that candidate. Knowing the whole configuration and knowing only the filter family are different problems.

## Reproduce continuity measurement on your authorized original(s)
```text
python benchmark_continuity.py my_16s_manifest.json new_metrics.json --allow-authorized-speech-household --model authorized_numeric_weights.npz --cal corresponding_calibration.json --device cuda
```
Manifest: `{"rows":[{"file16":"permitted_16s_mono.wav","group":0,"stratum":0}]}`. Supply distinct, local 16s PCM16 mono 16k recordings; anonymous integers seed hidden post-gain. No weights: identity/scalar controls still run, but no learned B80 result. It writes only aggregate scoring, not estimates, paths, recordings or identifiers. See CONTINUITY_AGGREGATES.json for published numeric limits.