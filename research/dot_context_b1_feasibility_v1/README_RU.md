# B1 — feasibility: подготовка train и независимого val-panel (CPU-only)

**Итог: NO_GO_FIXED_HELDOUT_AVAILABILITY. Обучение остановлено до первого optimizer update.** Это не результат качества модели и не свидетельство неработоспособности предложенного loss. Исправленный train-pool готов технически, но предзарегистрированный независимый val-panel не прошёл минимальную мощность: **23 < 24 физических Freesound-источников**, 69 < 72 пар. Не менять seed, пороги, состав панели или критерии после просмотра, не брать val в обучение. E6 закрыт.

Исходная логика `src` pinned fe16c5b1f9b0c1a5b098466f8ed67589d83eb615; execution HEAD 9a8f3fe1f4f71a2df4d820ffcd17d55171854ad4 (предыдущий B0 report-only commit). Все 110 source files совпали с точными raw-byte SHA B0 (CRLF-sensitive). Отдельный G5 checkout, CPU Python3.11.9, NumPy2.2.6/SciPy1.15.3. Исходный checkout и данные не изменялись. Никакого GPU, модельного inference, optimizer, checkpoint training или открытия test/E6.

## 1. Исторический train eligibility v1 — invalid READY

4/4 synthetic tests PASS. Все 4 canonical data SHA, 1600 train /200 val metadata, speaker/cached-X disjoint; val waveform не загружался. CPU prepare 21.35s, verify 2.44s, READY по basename:

- 160 пар, 105 basename источников, max2/basename; alpha 1/.5/.25 =53/47/60.
- 354 scanned, rejection: 192 no qualified prior/target aperture, 2 ниже frozen centered RMS .0005.
- Независимый строгий физический audit: train353/val91 Freesound ID, overlap0; 88 accepted physical sources; **max11** при cap5. Два кластера (7 и11 пар), 18 строк принадлежат источникам over cap, excess8. Это нарушение заранее заданной балансировки, несмотря на basename READY. `v1` cache запрещён для trainer; не перезаписывался.
- Replay all160 within tolerance (maxrel9.458e−8/maxabs1.788e−7), но корректное воспроизведение DSP не исправляет ошибку кластеризации.

Не срезали 8 строк post hoc. Пересобрали новый v2 под фиксированными теми же лимитами и seed194521 с исправленным физическим source_id.

## 2. Исправленный train eligibility v2 — verified READY, но не разрешение начать training

6/6 synthetic tests PASS (включая canonical FS normalization, quota across takes). Изменена только техническая идентичность источников; прежние selection/aperture, alpha и min96/24, cap5, RMS .0005, alpha each≥20% неизменны.

| Показатель | v1 invalid | v2 corrected |
|---|---:|---:|
| Пары | 160 | 160 |
| Physical FS clusters | 88 | 85 |
| Max pairs / physical source | **11 (FAIL)** | **3 (PASS)** |
| Alpha 1/.5/.25 | 53/47/60 | 50/60/50 |
| Scanned | 354 | 353 |
| Reject aperture | 192 | 190 |
| Reject RMS floor | 2 | 3 |
| Group repeat/impact | 106/54 | 119/41 |
| Distinct speaker count | 128 | 125 |

Независимый audit v2: train folds1–3, val fold4, 353/91 фактический source ID, overlap0; 85 accepted, распределение rows per cluster 1:26 /2:43 /3:16; все source quotas/alpha gate PASS. 24 anchors maxrel8.894e−8/maxabs1.788e−7; все160 selected replay within tolerance, maxrel9.458e−8/maxabs1.788e−7. Train pool cache 160 приватных NPZ остаётся только на G5.

**Windows encoding:** исходная команда `python -B eligibility.py verify` дала exit1 `obsolete source policy`: Python3.11 locale cp1251, `Path.read_text()` ошибочно декодирует UTF8 en dash U+2013 в `source_policy`. Read-only проверка показала одинаковый schema, exact policy=True при явном UTF8, False при default, неизменный raw manifest SHA. Повторили ту же проверку `python -X utf8 -B eligibility.py verify`, exit0 160/85, все хеши, shapes и projection invariants verified. Никакие guards/cache не менялись. Prepare21.84s, verified2.41s. Future portability fix — explicit UTF8 reads.

v2 receipt SHA: summary `ae5321f50f33c3c70f7ac6fa2dfcc218e65c5e83042f84a3ac468a893ced73cd`, READY `a6bd00bc56c78f12aed9609838de440932274b86d590bf89145582f51a3f2799`, private manifest `221b6de47e9d26a80fc47b99487d7adf837ee9141ba88b7cda7063e013aeae67`. Actual receipts with IDs/arrays remain local; here only SHA and summaries.

## 3. Final heldout evaluator v3 — NO_GO

Final physical-source v3 package passed exact archive and 15 internal member SHA. Three synthetic routines passed (4.86s total): 18 synthetic pairs, 90 analytical objective checks, gradient error ≤2.55e−11, q projection error ≤2.82e−9, actual score oracle/false template, content-identity mismatch rejection and clean-tail veto. No model inference.

CPU prepare at fixed seed194531: val-only controlled deletion, strict folds, one accepted mixture per physical Freesound ID, all three α for each source, min24 /target32. This is existing known-val dev, not independent new recording/E6.

- Candidate49 physical source groups, **eligible23**, pairs69 (23/23/23). Rejections:45 no qualified prior/target aperture.
- 68 parity-checked rows, maxrel9.340e−8, maxabs2.384e−7, canonical val.npy/val.json/train.json SHA matched. Physical source/speaker disjointness verified. No training or calibration with val.
- `prepare` 19:50:20–27 UTC, 6.58s, exit1 “insufficient actual val sources; no forced fallback; no complete panel”. Produced **only** status.json 850B, SHA `3ee1b6f419538950fe03fb26990207e9fb278504b3a73510793b753a4d923c22`. No READY, no PRIVATE panel/q/meta files. Consequently no verify_panel or baseline/model predictions and no B1 optimizer. The near-miss does not justify lowering frozen minima.

## 4. Availability / next decision

Read-only inventory G5 original project configured source dirs + immediate relevant project siblings: `data/raw`, `data/cache/manifest.json`, ESC-50 / LibriSpeech source paths absent, no recognized raw source directory/archive. Existing canonical Sound Only ZIP contains exactly four arrays/metadata entries, no raw audio/independent source manifest. An unused fold4 raw pool and new independent speech raw pool are **not established** within allowed G5 scope. Need an explicit authorized raw source library and a new preregistered independent panel, or a different testable hypothesis with valid frozen evaluation. No fetch/generation performed, no unsafe fallback.

## 5. Commands & reproducibility

Use a new isolated output directory per run and explicit UTF8 mode on Windows. Data path is existing authorized `sound_only_s45` (train.npy/json, val.npy/json). Hash all public source bytes against pinned B0 src snapshot before execution; check canonical data SHA in scripts. Do not override failure or copy a READY from another run.

```powershell
# source/eligibility_v1: historical invalid grouping only to reproduce defect, NEVER train its READY
python -X utf8 -B source/eligibility_v1/test_eligibility.py
python -X utf8 -B source/eligibility_v1/eligibility.py prepare --repo REPO --train DATA --val DATA --out NEW_V1_PRIVATE_CACHE
python -X utf8 -B source/eligibility_v1/eligibility.py verify --out NEW_V1_PRIVATE_CACHE
python -X utf8 -B audit/audit_physical_source_v1.py --cache NEW_V1_PRIVATE_CACHE --data DATA --out NEW_V1_AUDIT_JSON

python -X utf8 -B source/eligibility_v2/test_eligibility.py
python -X utf8 -B source/eligibility_v2/eligibility.py prepare --repo REPO --train DATA --val DATA --out NEW_V2_PRIVATE_CACHE
python -X utf8 -B source/eligibility_v2/eligibility.py verify --out NEW_V2_PRIVATE_CACHE
python -X utf8 -B audit/audit_physical_source_v2.py --cache NEW_V2_PRIVATE_CACHE --data DATA --out NEW_V2_AUDIT_JSON

python -X utf8 -B source/holdout_v3/test_b1.py --repo REPO --out NEW_SYNTH_TEST_DIR
python -X utf8 -B source/holdout_v3/test_real_holdout.py
python -X utf8 -B source/holdout_v3/test_report.py
python -X utf8 -B source/holdout_v3/b1_real_holdout.py prepare --repo REPO --val DATA --train-meta DATA/train.json --out NEW_HELDOUT_V3_DIR
```

For test_eligibility.py set PYTHONPATH to authorized pinned REPO (and TEMP/TMP to isolated scratch) before tests. Actual prepare v1/v2 ran `-B` with Windows default; v2 verify needed `-X utf8`; holdout v3 ran UTF8. The source files here match original Library packages; hashes and code versions in `results/decision.json`. `SOURCE_ARCHIVE_MANIFEST.sha256.json` in holdout_v3 refers to exact original package, not this report. Original synthetic example CSV/files intentionally omitted; tests regenerate them. Public publication manifest covers exactly this bundle. No source IDs, private rows, data arrays, audio, model weights, credentials or local private paths included.
