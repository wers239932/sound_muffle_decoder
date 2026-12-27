# Expanded real donors and limits of additional iterations (B92–B95)
Primary normalized shape error: 100 * ||RMS(X)/RMS(Z) Z − X|| / ||X||. Equal RMS gain is for scoring, not inference. A silent estimate of nonzero X scores 100%. Also report actual waveform RRMS, reference-optimal gain aligned shape, SI-SDR, RMS level ratio in percent and signed/absolute level error in dB; RMS is not perceived loudness.

## Fresh donors and fixed splits
Sources: [LibriSpeech official OpenSLR](https://www.openslr.org/12/) CC BY4.0 (Panayotov et al., LibriVox book readings), [OpenSLR train.360 viewer](https://huggingface.co/datasets/openslr/librispeech_asr) individual authorized recordings; [ESC-50 author registry](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) original CC0/CC-BY, collection CC BY-NC3.0. All 1800 old manifest rows excluded by normalized speaker integer, physical Freesound source and creator. Role memberships reserved before audio; zero intersections. Downloads 46.19MB. 61 real noise tracks, 78 reading clips from 39 readers; conservative fixed offline YAMNet flagging discarded 21 noise tracks (no replacements; not a human content-clearance claim). No raw recordings, identifying metadata, case hashes, chapters or weights in public branch.

| Role | distinct human readers | independent recorded noise creators/sources | reading clips | noisy mixtures | clean |
|---|---:|---:|---:|---:|---:|
| TRAIN | 22 | 23 | 44 | 184 | 44 |
| CAL | 6 | 8 | 12 | 64 | 12 |
| TEST | 11 | 9 | 22 | 72 | 22 |

Mix real 4 s crops digitally (not a physical common room), per source eight fixed SNRs −5,−2,0,6,9,12,15,18 dB, independent full-window target level −48..−12dBFS, single safety gain max .9 peak. Four NoiseReduce 3.0.3 native views: actual full nonstationary default, full stationary=True, each other setting native default; plus random partial strength 5..32dB FFT512/hop128 in both branches (k .8..2.2, tau log .4..3s, sigmoid slope4..15). Full default 1024 FFT/256hop, prop_decrease=1. Hidden g post-level −12..0dB shared full/partial per mode; PCM16 Y, score X*g. Family+Y is the only deployment input.

## B94 donor expansion
Fixed B83 12 candidate inverse residuals, ExtraTrees projection regression and constrained QP, no architecture change. Old-only 228 scenes: old B68 TRAIN matching new SNR/gain/conditions and clean fraction. New-only 228; equal-budget 50/50 228; all 456. Four views each, independently fit the same architecture. Independent NEW CAL76 scenes/304 views for shrinkage/refusal; no held TEST. TEST94 sources, 376 views nested within 11 readers/9 recorded noise sources.

| Method | equal-RMS shape median | raw waveform error median | RMS level % of reference | raw worse than Y |
|---|---:|---:|---:|---:|
| Native Y | 42.93% | 65.05% | 40.46% | 0 |
| Reference-optimal scalar Y | 42.93% | 41.93% | 90.78% | 0 |
| Historical B80 full | 25.64% | 41.93% | 91.94% | 71/376 |
| Historical B83 cautious | 20.70% | 35.4% | 80.71% | 35/376 |
| Old-only matched cautious | 21.06% | 35.28% | 82.06% | 23/376 |
| New-only cautious | 19.84% | 32.90% | 82.27% | 22/376 |
| Equal-budget old-new cautious | 20.12% | 33.43% | 80.95% | 24/376 |
| All old-new cautious | 20.54% | 33.11% | 82.98% | 23/376 |

Paired primary shape reduction from extra donors vs matched old-only: equal-budget +.056 pp [−.289,.414], all +.069 pp [−.125,.358], new-only −.047pp [−.442,.323]. Crossed speaker/physical group bootstrap, all span zero. No demonstrated material shape gain from adding data at this scale; difference of separate medians is not paired improvement. Newly calibrated cautious branches reduced raw-amplitude harm; real native nonstat full Y41.29→18.34% new-only/18.42% all, old-only18.69%; stationary full Y60.04→34.97% all. Mean abs level error ~3.55dB vs 8.60dB native. Sources mixed digitally; still not demonstration on unseen continuous rooms/calls.

## B95: iterating the predicted forward model
Initial B80 regressor estimates stationary inverse from Y. F path more fixed-point mask reestimation (9 CG iterations, .4 old and .6 solve); R path takes residual Y−D_hyp(x), 9-CG regularized inverse mask correction, tries .75/.30/.10/0 step minimizing hypothesis forward mismatch plus .012 squared departure from initial. Inference sees no original or true unknown D settings. Both original CAL gain-sensitive and later-requested equal-RMS stopping criteria selected zero additional steps before TEST.
New TEST equal-RMS medians: Y42.93%, initial25.64%; F1 25.68%, F3 25.77%, F6 25.76%, F12 25.69%; R1 25.64%, R3 25.80%, R6/R12 25.79%. R12 hypothesis forward error improves 3.66→1.45%, but actual paired shape worsens .09pp; 206/376 individually worse than initial. Diagnostic mismatch under actual hidden native operator on fixed 76 views .2871 initial/.2890 F12/.2938 R12. Thus optimizing the wrong forward operator more closely need not improve the original. These extra steps not promoted into everyday CLI.
## B92 pure ambient physical source
DEMAND NRIVER, Joachim Thiemann / Nobutaka Ito / Emmanuel Vincent, [DOI 10.5281/zenodo.1227121](https://zenodo.org/records/1227121), author CC BY-SA3.0. Only official ZIP ch01 through validated byte ranges; 300.004s creek, 8 deterministic 4s excerpts, no YAMNet flag (not human clearance). One site, no independent per-window claims; completely held from model fitting. Literal native full nonstationary: Y60.66→48.31% B80 /46.17% B83 cautious same-RMS shape. Raw native89.13→67.23% B80, even reference-only scalar57.8%; little reliable generalization to pure noise. No audio published.
Reproduce the negative extra-iteration finding with the optional reference-only diagnostic: `python benchmark_iterations.py authorized_pairs.json new_report.json --model local_numeric_B80.npz --allow-authorized-speech-household --device cuda`. Manifest schema `{"rows":[{"original":"aligned_permitted_reference.wav","observed":"native_output.wav"}]}`; both exactly 4s 16kHz mono. Provide authorized local recordings/checkpoint only, no source fetching. Reference is opened after running all estimates; program writes aggregate JSON only. Single-file CPU smoke and one real held-CAL GPU pair smoke completed against batched study: maximum normalized waveform RMS difference 0.00259 (0.26 percentage points) and hypothesized-forward RMS difference 0.00622 due to batch/numeric processing; not a bitwise match. Do not choose best iteration on held test; default original B80 remains preferred.
