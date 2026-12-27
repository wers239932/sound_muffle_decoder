# B105 — matched capacity/context test for direct spectrogram inverse mask

Previous B101 direct TF mask learned 793 parameters and had high oracle headroom but limited overall gain; B104 true complex phase oracle only +1.40pp beyond refined amp-only and failed 3pp threshold, so no phase learning here. Test one moderate-capacity context model, no architecture lottery. 

Frozen official MetricGAN+ native16k, unchanged suppression/peak normalization, Apache-2.0 pinned a196ce26b3bdace6fa1d819017584bdbcce462a8, checkpoint SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8. Real old authorized nonmusic sources only. No B94/B99/B102/AMI/VAL34/OPEN_DEV or other locked TEST use. 

## Paired protocol

B73 fold3 FIT128 (96 noisy/32 controls), CAL24 (16/8), OOF40 (30/10), grouped source/speaker/creator split, same exact cases in both capacity models. One actual source/view, native and quiet [-48,-35]/normal [-33,-18] dBFS pre-denoiser amplitude, common clip limit .97. Old historical sources used in separate prior development studies; this is internal source-grouped developmental OOF, not prospective unseen external donor proof. Frozen V1 fold3 and locked1 diagonal, equal-data ridge and tiny TCN controls. 

Same six observable normalized Y-only features, gain bounds [.25,12], objective angular waveform loss +.15 stable true FIT log-amplitude target weighted MSE +.002 log-gain². 
- Tiny: 793 parameters, 12 channels, two residual depthwise-separable 5×3 conv blocks with temporal dilations1,2.
- Larger: **19,105 parameters**, 48 channels, six residual depthwise-separable 5×3 conv blocks with time dilation1/2/4/8/16/32, frequency1/1/2/2/4/4. Longer receptive context approximately 253 frames, whole 4s clip.
- Same seed/data order/optimizer AdamW lr .001, weight decay .001, batch2, six epochs. CAL selects per-model epoch solely by shape/harms; tiny epoch6, larger epoch4. No OOF retuning. Same fixed positive mask output with Y phase, observed RMS output; true X labels only FIT and metrics. 

Exact audited native CPU torch2.7/compatible torchaudio creates FIT/CAL features, 17.5s. Standalone GPU model training torch2.11+cu130 (native torchaudio incompatible; did not change installed packages), RTX4060 idle before and released completely after, 21.9s. Larger peak CUDA allocated534MiB/reserved558MiB, tiny64.5/90MiB. Local FIT/CAL cache only; no OOF read till both weights/choices frozen SHA256 57c9a7753ea35f496a2934cd855341f4c6b62b3874f504026c4b72f1f5ef3f10. CPU OOF evaluation 18.8s.

## OOF result

Exact positive same-RMS relative error e(Z)=||rms(X)/rms(Z)*Z−X||/||X||, scoring only. Corrected square fraction median 1−e(Z)^2/e(Y)^2 per scene. Shape-only results preserve observed RMS, do not recover microphone-level amplitude.

| Noisy OOF n30 | e(Z) % | median corrected squared shape % | SI-SDR Δ dB | Severe harms | Improved |
|---|---:|---:|---:|---:|---:|
| Y | 73.81 | 0 | 0 | 0 | 0 |
| frozen V1 | 66.12 | 21.74 | +1.70 | 7 | 22 |
| locked diagonal1 | 67.61 | 20.33 | +1.68 | 7 | 22 |
| ridge | 62.14 | 22.67 | +2.03 | 3 | 24 |
| tiny matched 793 | 59.35 | 32.99 | +2.36 | 1 | 28 |
| larger matched 19,105 | **57.07** | **34.05** | **+2.76** | **0** | **30** |

Paired noisy larger−tiny corrected squared gain **+4.48pp [.48,+12.13]** crossed-speaker/noise creator cluster interval, paired e reduction +1.90pp [.24,4.29], SI gain +.415dB [.048,.937], no increase noisy harms. Meets predeclared noisy internal gain≥3pp positive interval. Larger−ridge +8.27pp [3.10,18.27]; vs V1 median+10.67pp [−15.07,40.62] uncertain. Raw RRMS noisy Y128.21→112.68%, level MAE10.01dB unchanged. This is about waveform shape, not original absolute level.

| Mode | n | e(Y) % | tiny e % | larger e % | paired corrected gain (larger−tiny) |
|---|---:|---:|---:|---:|---:|
| native | 10 | 71.41 | 58.45 | 55.57 | +4.98pp [.72,15.27] |
| quiet | 10 | 81.17 | 67.69 | 65.85 | +6.33pp [−2.15,16.43] |
| normal | 10 | 71.53 | 55.30 | 56.11 | +1.58pp [−4.14,24.08] |
| speech-only | 10 | 46.80 | 38.48 | 41.95 | +4.94pp [−11.96,11.29] |

Clean-control caveat: larger harms 3/10 vs tiny2/10; noisy larger0 vs tiny1. Total harms both3/40, but clean-control marginal e worsens. Prior V1 quiet 89.03%, 7/10 severe; both direct no quiet severe. Capacity hypothesis succeeds for noisy internal OOF, not general global safe promotion. Conditions and sources are limited; no test post-selection. No further architecture tuning. 

## Reproduction, no private data

Public capacity_core.py defines both exact network structures and loss. Use prior direct_core.py features/teacher, metricgan_core.py audited native CPU model and metricgan_shape_core.py unit/RMS. Prepare independent local FIT/CAL source CSV with same authorized actual mixtures and fixed pre-D level distribution; generate cache arrays F[N,6,T,F], Y complex64[N,T,F], T teacher loggain[N,T,F], W weights, U normalized X wave[N,64000], YU normalized Y wave, noisy boolean, Hamming window. This is local training data, not published. Feed batches to Net('tiny')/Net('larger') with waveform loss(F,Y,T,W,U,win) on compatible GPU Torch; no torchaudio needed in GPU process since D ran CPU and paired teacher is already computed. Six epochs, same seed and data order, independently select checkpoint on disjoint CAL using specified score, freeze state; only then evaluate separate source-grouped OOF/TEST. At inference direct positive gain from F, STFT multiply and ISTFT, preserve observed RMS. Never use original X/mask/source metadata. No true missing sound generation. 

Only architecture code, aggregate scores/protocol and official model pointer distributed. No cache, donor identifiers, recordings, model binaries or learned states. No claim of new external transplant or physical-room performance.
