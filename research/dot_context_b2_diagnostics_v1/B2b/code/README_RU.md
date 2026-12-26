# B2b · Диагностика наблюдаемости события от raw до декодера

**Не продолжение B1, не test/E6 и не новый критерий допуска.** B1 v3 остался NO_GO (23 физических Freesound source вместо необходимого 24, 69 пар, 49 кандидатов, 45 отказов по aperture). Ни одного optimizer step в B1. Этот опыт использует ровно эту не прошедшую панель только для exploratory проверки, на каком этапе теряется реальное событие. Не меняет B1 seed/eligibility, не добавляет один source, не генерирует READY, не модифицирует кеш/status. Не доказывает generalization или plateau качества.

## Что проверено в Dot

Свежий скрипт b2_observability.py включает *точные* B1 v3 b1_core.py, context_core.py, b1_real_holdout.py; pinned source хеши и SHA шести публичных Python исходников main fe16c5b1f9b0c1a5b098466f8ed67589d83eb615. Запуск test_b2b.py использует только искусственные шумы/импульсы и настоящий репозиторный specsub_soft, не реальную речь, не модели, не частные данные.

    python test_b2b.py --repo path/to/checkout --out path/to/new_test

12 синтетических пар (4 источника ×3 alpha). MAX |raw differential gain−1| = 1.37e−8; oracle gain error max2.55e−9. На этой искусственной проверке D mean differential gain .094623; local SDR_add .793315 dB; energy inside event 0.023665 × e², outside event 0.003959 × e²; C1 crop exact collision 0. Это *не* результат на реальных событиях. Проверены изменения input hash (reject), только rejected status с точными counts/SHA (reject READY), искусственный точный collision и положительная нижняя граница ошибки.

## Запуск на G5 в отдельном run, когда GPU свободен

Нужны canonical SoundOnly val.npy/val.json и train.json metadata (не train waveform), исходный **rejected B1 v3 status.json** и SHA его фактических байтов, 3 замороженных SoundOnly C0/C1/C3@600 checkpoint SHA, которые использовались в B0. Не использовать новые веса или другую B1 папку. Подставить реальные пути/SHA:

    python b2_observability.py --repo . --val runs/sound_only_s45 --train-meta runs/sound_only_s45/train.json --b1-status path/to/rejected_v3/status.json --status-sha <sha256> --c0 runs/sound_only_cuda_s45/C0_600.pt --c0-sha <sha256> --c1 runs/sound_only_cuda_s45/C1_600.pt --c1-sha <sha256> --c3 runs/sound_only_cuda_s45/C3_600.pt --c3-sha <sha256> --device cuda --batch 4 --out runs/b2b_observability_v1

Сверить status SHA и checkpoint SHA с зафиксированными записями, не с произвольными заменами. В PowerShell SHA можно получить Get-FileHash -Algorithm SHA256, привести lowercase. Не запускать одновременно с B2a GPU работой.

### Строгий identity contract

1. Проверяются точные хеши B1 v3 helpers и model/D source кода, исходный failed status SHA, ready=False, seed194531, 49 candidates, 23 eligible, 69 пары, 23 каждого α, 45 aperture rejects и отсутствие READY/manifest. Canonical вал и train metadata проверяются через неизменённый v3 verify_val, включая FS physical source/speaker disjoint, per-X SHA, fold4 val / folds1–3 train. Никакого fold5/test.
2. В памяти выполняется исходный цикл B1 v3 prepare (один принятый val row на физический FS, **все три** α=1/.5/.25 на этом row, тот же order/criteria/denoiser). Сравниваются ВСЕ поля фактически воспроизведённых counts, α, rejection counts, parity counts, canonical hashes и maxima с исходным failed status; любое отличие блокирует diagnostic. Целевой 24 gate не понижается, 23 остаётся NO_GO. Разделение source ×3 и raw outside W exact проверяется. Исторический NO_GO сохранил только агрегат status, **не per-pair manifest**, поэтому можно проверить детерминированное воспроизведение рецепта и counts, но нельзя заявить независимую проверку старых pair hashes. 
3. Сохраняется digest упорядоченного приватного манифеста: scene/source/α, target coordinate, исходный X SHA и хеши raw±,x±,q,event,s,n±. Перед/после каждой модели пересчитываются хеши байтов, требуют тот же digest; также SHA actual crop для каждой модели в отдельном aggregate digest. Model inference только eval/inference_mode, без optimizer. В конце повторная проверка неизменности rejected status. Ни приватный манифест, ни per-scene цифры, ни аудио не записываются.
4. Независимые агрегатные файлы aggregate_dsp.json и aggregate_C0/C1/C3.json по завершении стадий, summary.json в конце (state DIAGNOSTIC_COMPLETE, b1_ready:false, no_training:true, promotion:false). Это **не** receipt COMPLETE/READY для B1. Код не принимает out внутрь папки B1 failed/cache и создаёт новый каталог. Частный источник raw никогда не грузится снаружи.

## Что означают метрики

- RAW = оригинальная парная композиция из S и N (q проверена против e_actual; raw differential projection ≈1, изменение вне W побитово 0). D = actual stock specsub_soft на полной 4s паре. C0/C1/C3 = трёх замороженных моделей на **том же D**; собственный crop [1,2), [0,2), [0,4), общий выход [1,2). Никакого нового swap или phase shift, это отдельный B2b, не B2a.
- Signed q projection: gain_plus=<y_plus−n_minus,q>, gain_minus=<y_minus−n_minus,q>, gain_diff=<y_plus−y_minus,q>. Local SDR_add сравнивает y_diff с e в W. Эти величины считаются одинаково на 1s RAW, D, декодерах. Абсолютный RAW/D g-minus содержит нелинейно обработанную переднюю речь/bed и **не является** доказанной дорисовкой декодера; D projection лишь measurement downstream observable waveform.
- Энергия Δ/||e||² отдельно внутри W и вне W: для RAW/D full geometry (4s) и для всех stages target geometry (1s). Не сравнивать full4s outside с model1s outside как будто размеры равны. Отдельно D target/guard (±2048), относительный L2 к minus, actual crops C0/C1/C3 relative energy/distance и совпадение SHA. Для точного collision crop детерминированный декодер не может отличить два выхода; нижняя граница average pair target SSE = ||e||²/4 (общий midpoint). При отсутствии collision даже очень малая q projection не доказывает информационно-теоретическую невозможность: могут быть phase/other waveform/context cues.
- До/после D: насколько совпадает surviving differential waveform с e. После модели: улучшилась ли local SDR_add/ошибка signed gain либо модель ослабила surviving signal; с ростом gain проверять истинную ошибку, вне-W энергию и absolute null. Null/gain_diff рассматриваются вместе (shared hallucination может скрыться в дифференциальном сигнале).
- Alpha — коэффициент контролируемого удаления существующего N, не уровни B0 −12/−20 и не аннотации первого шага. Отдельно α=1/.5/.25 и pooled; equal physical source means плюс scene means, medians, p05/p95/tails. Парные source-cluster bootstrap 4000, фиксированный seed194574, для средних дельт/abs null p95 difference; 23 независимые FS clusters по метаданным, не 69 независимых источников. CI exploratory, не новый B1 threshold, не continuous FP/min.
- Если D почти подавил q-event, а модель не восстанавливает, сначала проверить observation/uncertainty и реальные новые источники; если appreciable q-event survived, а decoder его убирает/искажает, фазовая/shift-equivariance диагностика B2a более обоснована. Ни один признак в одиночку не доказывает причинную невозможность или выигрыш модели. Не использовать этот report для выбора нового teacher/порогов на rejected panel.

Архив содержит только код и синтетические агрегаты. Репозиторий, Mac, G5/cache и B1 NO_GO в Dot не менялись.
