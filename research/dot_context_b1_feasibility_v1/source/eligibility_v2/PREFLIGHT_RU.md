# B1: eligibility v2 — физические Freesound ID, без GPU и обучения

Код `eligibility.py` + `b1_core.py`. Размести в отдельном каталоге на разрешенном G5, не внутри src/рабочего B0 run. Не публикуй `--out`: сохраненные пары/refs — приватные train данные. Никаких E6/test/внешних данных. В Dot выполнены 6 синтетических тестов с настоящим repo specsub_soft: ready/identical plan, недостаток source→NO_GO, измененный cached X→hard fail, отсутствие READY→hard fail. Реальные данные здесь не читались.

Предыдущий v1 ошибочно группировал basename (разные takes одного источника); первоначальный G5 preflight был READY на 160 строк при max11 на физический source. Это **невалидный READY**, не использовать, не перезаписывать и не возобновлять. V2 требует новую папку `--out`; старый schema/manifest запрещен в `verify`. Повторяем тот же predetermined candidate order/seed/alpha и неизменные пороги, но grouping/cap по физическому ID. Никакого optimizer update до нового READY.

## Запуск на G5 из активного Python окружения

Пример PowerShell, подставить реальные пути. `--train` и `--val` принимают каталог с train.npy/train.json и val.npy/val.json или конкретный train.npy/val.npy. `--out` новый отсутствующий каталог, никогда не прежний B0/Windows run. Repo `src` должен быть clean, commit и exact source SHA фиксируются; данные должны совпасть всеми 4 SHA с canonical `results/metrics/sound_only_s45_data.json`.

```
python -B <путь_к_скрипту>/eligibility.py prepare --repo <repo> --train <repo>/runs/sound_only_s45 --val <repo>/runs/sound_only_s45 --out <private_new_b1_prepare_dir>
python -B <путь_к_скрипту>/eligibility.py verify --out <private_new_b1_prepare_dir>
```

Если B0 использовал реальные дополнительные heldout источники вне canonical SoundOnly val, подать `--extra-heldout <manifest.json>` (повторяемо; row list с source_id/file,speaker,sha). Скрипт нормализует `fold-FreesoundID-take-target.wav` в `freesound:<ID>` (fold1–4, target0–49, reject ambiguous). Разные дубли/takes одного Freesound ID — один физический кластер; cap5 относится к нему. Проверяет точный нулевой overlap физических ID, speaker и уникальные cached-X SHA, не притворяется что имеет оригинальные raw source content SHA. B0 synthetic не читается и не используется. Val array только whole-file SHA, **не загружается/не участвует в отборе**. Проверяются все train rows finite, shape/type/cached-X hash, 1600/200 и canonical group counts.

`prepare` выполняет deterministic candidate order `b1_core.select_plan` seed194521, фиксированный alpha grid1/.5/.25, реальные TRAIN `repeat/impact` refs, 128ms energy-rise proxy (не ручная attack annotation), tapered controlled deletion; exact raw outside target event support, shared peak scale, actual D(full4s) отдельно ±. Проверка D(S+N) cached X на 24 фиксированных anchors (seed194522) и каждой принятой строке, tolerance rel/max≤1e-5 (большая ошибка: BLOCKED до тренировки). Суммирование q orthogonalized; wrapper добавляет frozen centered actual event RMS≥.0005. Want160, min96, min24 **physical Freesound ID** clusters, max5/physical ID, alpha each ≥20%; fail if not met. Метрики без model output. `summary.json` — counts, rejection reasons, fingerprints, no actual source IDs; только его можно передать в отчет. `private_manifest.json` и `pairs/*.npz` содержат source IDs и actual derived train waveform — остаются на машине. `READY.json` создаётся только после достаточных counts; `verify` пересчитывает hashes, shapes, source quotas, q·e/s/b и обязательный receipt. NO_GO exit2 либо BLOCKED exit2, не запускать training. Не понижать пороги после просмотра eligibility.

Пара cache `pair-XXXX.npz` имеет data (2,3,64000) float32 rows plus/minus, channels x,s,n; q (16000,), event (64000,). Private manifest определяет exact order/source/projection/checksums. Следующий trainer использует только verified READY. Это первый блок для реального G5: он **не выделяет GPU и не запускает optimizer**.
