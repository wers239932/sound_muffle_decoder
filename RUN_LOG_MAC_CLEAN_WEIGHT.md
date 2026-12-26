# RUN_LOG_MAC_CLEAN_WEIGHT — Mac-серия «clean-loss weight и состав батчей» (M0–M3)

Статус: **в процессе** (этот файл заполняется по мере завершения этапов; финальная версия коммитится в конце серии).

Ветка: `research/mac-clean-weight` (от `main` @ `ae11097`).
Коммиты кода серии: см. `git log --oneline ae11097..` (mcw_train / mcw_prepare / mcw_verify / mcw_eval / mcw_report + тесты).

## 1. Вопрос серии

Помогает ли увеличение веса clean-компоненты (w_clean=2 → 4 → 8) и/или стратификация батчей (36×(3 clean+13 noisy) + 9×(4 clean+12 noisy)) снизить остаточный шум на чистых сценах (clean_rms / clean_p95 / clean_max_20ms) без потери подавления шума (N% по ambient/transient/varying) и событийных метрик — против M0 (w_clean=2, shuffle; воспроизведение исходного R2) и против exp11c.

Критерий успеха (пре-регистрация): guarded_success ≥ 2 из 3 сидов на первичной эпохе 21. Отрицательный результат фиксируется так же полно, как положительный. Рост NCC без улучшения восстановления событий победой не считается.

## 2. Протокол (заморожен)

- Данные: те же 720 train (144 clean + 576 noisy) / 240 val (48 clean) specsub_soft смесей, сиды генерации 1301/1302; источник — детерминированный `build()`, побитово сверен с верифицированным Mac-кэшем `runs/specsub_soft/p15_cache` (см. §6).
- Инициализация: идентичные сеяные случайные веса (рецепт exp11c / Phase 19 R2) для всех вариантов внутри сида; SHA-256 в `frozen.json` и проверяется при каждом старте/резюме. M0 математически идентичен исходному R2.
- Оптимизация: оригинальный AdamW + scheduler, lr 3e-3 (cosine), batch 16, 45 шагов/эпоху, 24 эпохи = 12 960 обновлений на руку; clip 50; clean_ref_rms 0.01; R2 residual; w_garb_abs=0.55, w_sp_abs=2.5, w_sp_corr=3.0.
- Варианты: M0 (w_clean=2, shuffle), M1 (w_clean=4, shuffle), M2 (w_clean=8, shuffle), M3 (w_clean=2, стратифицированные батчи 36×3+9×4 clean). M0/M1/M2 — идентичные веса и идентичные исполненные батчи (проверяется подписями каждой эпохи); M3 — детерминированное расписание от (clean_mask, seed, epoch), проверяется регенерацией.
- Сиды: 45, 46, 47. Сначала полностью сид 45 (все 4 варианта), затем 46 и 47.
- Backend: CPU, 6 потоков на процесс (MPS проверен: все ops корректны, но 3.07× медленнее CPU — 13.8 с против 4.5 с на 3 шага; для однородности всех сравниваемых пар выбран CPU).
- Логирование: на каждый шаг — clean_count, clean_raw до clamp, clean_clamped, взвешенный clean-вклад, total loss, lr, grad norm; на эпоху — 45 записей, сумма clean_count=144, медиана/p95/max clean_raw, доля насыщенных шагов, подпись батчей, SHA расписания (M3).
- Сохранение: атомарные чекпоинты каждой эпохи (model/optimizer/scheduler/RNG всех трёх генераторов/позиция/метрики/конфиг); держим все эпохи 18–24 отдельно; ≥2 последних верифицированных resume-состояния.
- Оценка: первичная эпоха 21; стабильность 18–24; сравнение против M0-того-же-сида и exp11c.

## 3. Доказательства корректности (smoke)

Каталоги `runs/mac_clean_weight_smoke/<V>/s45` (2 эпохи по 4 шага, отдельный каталог на вариант):

- Resume-эквивалентность: непрерывный запуск против запуска в двух процессах с resume — чекпоинт эпохи 2 побитово идентичен (model, optimizer, batch_signature, clean_steps, batch_indices). Лог: `runs/mcw_smoke.log`.
- M0/M1/M2: подписи и исполненные индексы батчей идентичны; clean_weighted масштабируется 2:4:8 при одинаковом clean_raw.
- M3: собственное расписание, состав clean в батчах соответствует плану.
- Unit-тесты: `tests/test_mcw_train.py` (15 тестов: стратификация/детерминизм/дайджесты/статистики/VARIANTS) + все существующие laptop/p19-тесты (31) — OK.

## 4. Результаты

<!-- Заполняется после завершения обучения и оценки: mcw_summary.csv, mcw_epoch21.csv, mcw_stability.csv, mcw_saturation.csv, mcw_events_deltas.csv, mcw_snr.csv, mcw_fg101.csv, mcw_shifts.csv, mcw_voice.csv -->

### 4.1. Первичная эпоха 21 (guarded_success по сидам)

_(placeholder)_

### 4.2. Стабильность 18–24

_(placeholder)_

### 4.3. Clean-loss статистика и насыщение

_(placeholder)_

### 4.4. События (NCC recall / FP/min, SDR добавленного события)

_(placeholder)_

### 4.5. Тихий фон по SNR, сильный ambient, fg-101, сдвиги 1/2/4 мс, loudspeaker_voice

_(placeholder)_

## 5. Вердикт

_(placeholder: по критерию ≥2/3 сидов на эпохе 21; отдельно — не улучшилось ли восстановление событий)_

## 6. Provenance

- exp11c: `results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt`, SHA-256 `621d801e…` (совпадает с `laptop_s45_frozen.json`).
- Baseline-оценка exp11c на Mac воспроизводит Windows-пилот (`results/metrics/laptop_s45_baseline.csv`) в пределах документированных кроссплатформенных допусков (CROSS_TOLERANCES из p19_mac_eval); расхождение только из-за float-ядер — аудит в `panel_audit.json` каждого root и `results/metrics/mcw_panel_audit.json`.
- Данные: `build()` побитово идентичен кэшу p15 (input/speech/noise + метаданные), проверено при подготовке каждого root.
- Веса эпох 18–24 всех рук: `runs/mac_clean_weight/weights/<V>_s<seed>_e<epoch>.pt` (на Mac, в git не входят).
- Полные логи парности/чистоты: `results/metrics/mcw_pair_verify.json`, `mcw_clean_loss_stats.csv`.

## 7. Расположение артефактов на Mac

- Корни обучения: `runs/mac_clean_weight/<M#>/s<seed>/<M#>_s<seed>/` (epoch_*.pt/json/csv, summary.csv).
- Логи очередей: `runs/mcw_queue_<M#>_s<seed>.log`, статус: `queue_status.json` в каждом root.
- Метрики серии: `results/metrics/mcw_*.csv|json`.
