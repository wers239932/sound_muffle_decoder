# B7 — frozen diagnosis of near-silence, TRAIN ONLY

Постфактум исследование механизма, без optimizer, без изменения B7, без использования dev для подбора. Точные первые8 исходных train batches (те же, что dry), пересчитаны D и сверены все первые9 pair manifests (девятая для anchor). Пять frozen snapshots init/A30/B30/A90/B90 ×8 =40 rows. Состояние модели и отсутствие parameter.grad проверены. Original B7 PLAN SHA8f806b6e5d74206e44b6fef1888d3f4a19949a8bd0bf0d18ef08520cd6057476. В первом диагностическом скрипте manual carrier multiplication reassociation нарушила строгую byte parity: остановка до каких-либо результатов. В v2 восстановлен исходный порядок умножения, явный float32 replay O, manual forward bitwise совпал на каждом из40 batches. Не менялись модель/веса/исходные train data или scientific gate. Оба скрипта и исходный error log сохранены в приватном архиве. Диагностические результаты не используются для выбора старого checkpoint.

## Прямое evidence, median across eight exact batches

| Quantity | Init | A30 | B30 | A90 | B90 |
|---|---:|---:|---:|---:|---:|
| Noisy physical loss contribution | .56137 | .56039 | .56038 | .56079 | .56080 |
| Clean physical loss contribution | .44636 | .01871 | .01868 | .00695 | .00672 |
| Signed pair loss contribution | .04643 | .04729 | .04729 | .04737 | .04737 |
| Observation loss | 1.04449 | .55792 | .55783 | .54952 | .54881 |
| Noisy-output RMS | .002898 | .0001585 | .0001583 | .00008362 | .00008188 |
| Clean-output RMS | .002951 | .0001619 | .0001617 | .00008273 | .00008095 |
| Obs-output RMS, noisy | .002875 | .0002143 | .0002136 | .0001766 | .0001728 |
| Energy-weighted mask M RMS | .10088 | .01680 | .01685 | .01537 | .01499 |
| Energy-weighted inverse H RMS | 1.00893 | .74437 | .74537 | .53216 | .52961 |
| Energy-weighted product M·H RMS | .10175 | .01252 | .01258 | .008218 | .007982 |
| Signed differential event gain | .01891 | .003346 | .003355 | .002205 | .002182 |
| Clean/output gradient RMS relative to noisy median | 13.93 | 10.67 | 10.69 | 8.41 | 8.34 |

Noisy physical target RMS .01403459 and true O RMS .00439417 across snapshots. Ideal event differential gain1. Restoration didn't improve materially even on replayed original train rows; observation loss fell by predicting quiet O, not by demonstrating accurate intermediate recovery.

Full parameter weighted gradient norms by contribution at init: clean8.8748, noisy.26548, signed pair.02858. Clean ~33.4× noisy and310× signed pair. Source of per-waveform gradient imbalance: divide each sample by rms(target) clipped at .001, whereas typical noisy target .01403; each clean sample's residual normalized much more strongly. Median cosine clean vs noisy+pair initially +.9688; gradients agree on suppressing nuisance at init. Observation vs physical base cosine .9849, so adding observation auxiliary initially reinforces the overwhelming shared direction. Later A90 clean .43860 / noisy .14608 / pair .01800, cosine clean vs restoration −.7171; B90 .46429/.14503/.01792, cosine −.7745. Observation vs base cosine A90 .0678, B90 −.0028. Per-trunk, obs-head, inverse-head norms and sample-level values in DIAGNOSIS.json.

This directly demonstrates collapse in the particular common loss/architecture/budget. It does not prove larger network or sufficiently different objective would fail, or precisely isolate every causal mechanism. In particular, near-silence already improves the objective, so 「just train longer」 is not an evidenced fix. Extra B7 budget is not authorized or recommended.

## Oracle-only carrier feasibility (8 original train pairs)

FFT-domain radial projection disk relaxes actual component bounds (optimistic). Reference O/N and their phase known from construction only, not available at inference. Clip each reference bin amplitude while preserving oracle reference phase, reconstruct with stock iSTFT; not an optimum for waveform metric, not deployable model, not proof learned feature extractor can reach it.

| Method | Mean gdiff | Local SDR_add dB | Physical SDR dB |
|---|---:|---:|---:|
| Raw processed X | .18467 | 1.5228 | −6.5572 |
| Exact O=D(S+N)−D(S) | .18467 | 1.5228 | 1.5833 |
| O clipped to disk2·|X| | .17747 | 1.4390 | 1.5610 |
| Ideal N disk4·|exact O| | .58490 | 5.0187 | 5.6895 |
| Ideal N disk4·|clipped O| | .57065 | 4.8276 | 5.5989 |
| Ideal N disk8·|X| | .79415 | 7.1986 | 10.4179 |

This provides constructive oracle witnesses that far more recovery can be represented in relaxed carrier limits than actual gdiff≈.002. A disk is broader than componentwise tanh square; cannot conclude exact B7 bounded param or local model can realize this. Observation supervision may be scientifically useful in another model; B7 is not a positive result.

## Reproduce

Use complete private B7 archive, exact pinned repo path is the internal original run's PLAN. Python/PyTorch CPU as B7. Read-only:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B diagnose_b7_v2.py --b7 /path/to/b7_gradient_budget --run /path/to/b7_gradient_budget/run1 --out NEW_DIAG

No optimizer allocation or update. DIAGNOSIS SHA2403d7b809797197b044ed52f1c9e72d4c62e47b7c6268bc625741917ac16dcc, COMPLETE SHA35780362438c93bb4b214cb957e812780ddda96af7be8fee4999c8c10d7505a2.


## Public provenance

This is a publication copy. The failed v1 traceback retains its original error and lines; only the two occurrences of the internal absolute diagnostic root are replaced by the neutral placeholder `<DIAG_ROOT>`. Original archive, manifest and raw logfile SHA256 are recorded in PUBLIC_PROVENANCE.json. All diagnostic Python sources, DIAGNOSIS, COMPLETE and successful v2 log are byte-identical; this redaction does not change numerical results, gate, run provenance or model state. No private checkpoint bytes are included.
