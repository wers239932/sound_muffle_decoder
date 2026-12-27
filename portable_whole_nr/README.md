# Stationary NoiseReduce: approximate the original whole recording

This is the **frozen B80 stationary-hypothesis** research prototype, independent of the old experiment harness. It estimates the entire original mixture of human speech and a nonmusical household/background recording, not an isolated background. Supply one **already processed** mono, 16 kHz, exactly four-second WAV. The reported denoiser family is NoiseReduce; do not specify its actual attenuation, mode, mask, clean source, or original gain. A known family does not make the inverse unique.

No microphone, network, automatic download, ambient file search or model-service key. No source audio, private manifests or original weights in the public package. Use only your own or expressly authorized **nonmusical** material. Do not use for recovery of protected music or private conversations without consent.

## Install and test without any audio or checkpoint

Use Python 3.11 or 3.12 and an isolated environment. The laptop used NumPy 2.2.6, PyTorch 2.11.0+cu130, SoundFile 0.14.0, and (training only) SciPy 1.15.3, scikit-learn 1.6.1, noisereduce 3.0.3 and joblib 1.5.0. For a matching CUDA build, install PyTorch using its official platform selector before installing the requirements; CPU is supported.

```shell
python -m pip install -r requirements-runtime.txt
python -m unittest -v test_smoke
```

The six numeric invariants need neither private data nor weights. They do not check real-world audio quality.

## Restore one authorized file

Use a matched numeric model and its calibration JSON. A newly trained pair is described below. The calibration JSON supplied here is only for the original B80 artifact; do not mix it with new weights.

```shell
python inverse_nr.py processed_4s.wav estimated_4s.wav --model model.npz --cal calibration.json --mode cautious --device cpu --allow-authorized-speech-household
```

`--mode cautious` is the default. It applies the CAL-fitted part of the proposed correction; `full` and `adaptive` are explicit alternatives. `--respect-rejection` keeps the input untouched for a heuristic rejection, not a safety guarantee. The program refuses to overwrite either the input or an existing output. WAV output is **FLOAT**, never independently normalized or limited; the sidecar reports peak, estimated parameters, actual action, weight SHA, input SHA and runtime. Listen at a safe level. Only restore the recorded mixture on the observed WAV's scale; the initial microphone level cannot be inferred here. Arbitrary durations, file formats or sample rates are deliberately unsupported.

If you already possess the authorized authors' original local B80 estimator, an optional one-time conversion accepts **only SHA-256** `e876ce4f05f67d4d0ba14f57e723af0569177912ba297a543dad3cfe6717d85d`. Install the training requirements for that conversion. Never open arbitrary pickles. Runtime does not use pickle or scikit-learn.

```shell
python export_verified_forest.py development_estimator.joblib noise_reduce_b80_trees.npz
```

Registered data-only numeric archive SHA-256: `8b268093ab39a48cebcb880f824e82058b3d43177f4e7a667da1226b66099c3e`. If you do not have this checkpoint, train below. Neither binary file belongs in a public commit.

## Train on an explicitly supplied local corpus

Prepare four-second 16 kHz mono stems from authorized recorded speech and real household sounds. Stems must already have the desired physical relationship: `X = speech + noise`. Do not normalize each independently after the fact. A row without noise is a speech-only control. Use a **physically disjoint** TRAIN/CAL split; hold a further independent set out for evaluation. The code rejects overlaps in speakers, background recording IDs, recording creators and exact WAV file bytes; correct identifiers and honest secondary data provenance are still your responsibility. File paths are resolved only under `--audio-root`. Nothing is automatically retrieved.

Manifest schema (JSON array; placeholders below, not distributed data):
```json
[
  {"split":"TRAIN","scene_index":0,"speaker_id":"r01","speech_wav":"speech/a.wav","noise_wav":"environment/a.wav","noise_recording_id":"physical01","noise_creator_id":"author01","authorized_nonmusical":true},
  {"split":"CAL","scene_index":0,"speaker_id":"r20","speech_wav":"speech/b.wav","noise_wav":null,"noise_recording_id":null,"noise_creator_id":null,"authorized_nonmusical":true}
]
```

The engineering minimum is 20 TRAIN / 6 CAL scenes; this is **not** enough for a defensible population claim. The reference development used 672 / 81, with separate DEV and a frozen later evaluation.

```shell
python -m pip install -r requirements-train.txt
python train_from_manifest.py scenes.json --audio-root stems --out new_fit --device cuda
python inverse_nr.py observed.wav restored.wav --model new_fit/model.npz --cal new_fit/calibration.json --allow-authorized-speech-household
```

Training computes native noisereduce outputs on two recorded in-support settings per scene (stationary strength/threshold continuous, hidden postgain −12…0 dB, PCM16), and a subset of nonstationary examples for the mode-confidence estimator. The omitted interpolation region is never fitted. Seven candidate stationary inverses produce waveform-only features; one ExtraTrees model estimates attenuation/threshold, one a scalar boost, one stationarity. Separate CAL clips determine joint uncertainty width, cautious residual amount and rejection cut. Exact captured audio, source-specific splits and the once-used B80 panel are not distributed. This reproduces the method on supplied inputs, **not identical published scores or identical bytes for a new corpus**.

## Score a separate set without fitting

Use a JSON array of objects with `observed_wav`, `reference_wav`, `speaker_id`, `source_group`, and `authorized_nonmusical:true`. Denote a source by a stable physical recording identifier; for a clean control use an anonymous clean-utterance group. References must already be whole original mixtures on the observed file gain scale. Do not choose gain, lag, windows, thresholds or methods from this held-out set.

```shell
python evaluate_pairs.py independent_pairs.json --audio-root test_audio --model new_fit/model.npz --cal new_fit/calibration.json --out evaluation.json --device cpu
```

Reports identity, learned amplitude-only, a privileged best scalar using the reference, full and cautious inverses; relative waveform RMS, ordinary SDR, scale-invariant SDR, multiresolution spectral error, direction of added signal, count of degraded files, and paired clustered uncertainty. Outputs aggregate metrics, not audio.

## How strong is the original finding?

On a once-opened mixture-inversion evaluation of 108 source-disjoint four-second scenes (14 readers, 20 actual household recording IDs; 80 mixtures and 28 clean controls), median relative error was 61.7% observed, 50.1% learned volume, 41.2% best possible single volume chosen from the reference, 28.9% estimated, 28.0% cautiously corrected. Paired SI-SDR improvement over a scalar-only correction +10.72 dB [8.61, 12.98], simultaneous reader/source bootstrap. In gain-dependent SDR the advantage over the oracle scalar was +2.45 dB [−0.10, 6.27]: this last interval includes zero. Full correction harmed 19/108; cautious correction 6/108. These donors had been used previously for a **different** task. Not a field-call, universal NoiseReduce, speech-intelligibility, or exact reconstruction claim. Indicators break on unexpected geometries, AGC/codecs and other modes. See the results report for nonstationary stress and limitations.

On eight authorized prior CAL clips the numeric CPU runtime agreed with the frozen research GPU response to maximum relative waveform error 9.2e−6; CUDA matched exactly on that panel. A separate end-to-end command-line smoke trained on 24 optional TRAIN / 8 CAL real recordings and rendered a new WAV; this is plumbing evidence, not a reported research score. The registered 53 ms per 4 s on the 4060 is **batched** with warm model; a cold Python single-file test took roughly 4–5 s.

## Sources and redistribution

See [DATA_AND_THIRD_PARTY.md](DATA_AND_THIRD_PARTY.md). Public code is not permission to distribute source recordings, private identifiers or training checkpoints.