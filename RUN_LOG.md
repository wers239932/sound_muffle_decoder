# RUN_LOG — фаза 12, пункт 1 и контрольный запуск пункта 2 (Mac ARM)

Дата: 21–22 декабря 2026. Задание: START_GLM.md (перенос окружения на Mac, baseline-проверка val против Windows, одна контрольная эпоха ft01 из exp11c). Шумодав: specsub_soft. Устройство: CPU (MPS не использовался).

## Окружение

- macOS 15.8.3, arm64 (Apple Silicon), RAM 32 ГБ, свободно ~53 ГБ на старте.
- Git: ветка main, коммит 20e49de, рабочее дерево чистое.
- Python 3.11.18 (Homebrew python@3.11), venv `.venv` в корне клона.
- Версии: torch 2.6.0, numpy 1.26.4, scipy 1.15.3, pandas 2.3.3, scikit-learn 1.9.1, soundfile 0.14.0 (libsndfile из brew), noisereduce 3.0.3, pyarrow 16.1.0, av 18.1.1, huggingface-hub (из requirements), pystoi 0.4.1, transformers 4.57.6, requests 2.34.2. `pip check` — без конфликтов.

Замечания по установке:

1. `brew install python@3.11 libsndfile` — python@3.11 и libsndfile отсутствовали, установлены.
2. openslr.org не отдавал тело GET-запросов для не-браузерного User-Agent (HEAD проходил, GET «висел»): `download_data` сначала простаивал 15 минут без байта. Помогло подключение VPN — после него python-requests качал напрямую. Код скриптов не менялся.
3. pip поставил pyarrow 27.0.0 (в requirements.txt pyarrow не зафиксирован), он требует numpy>=2, а закреплён numpy<2 → `download_demand` падал с ImportError. Лечится `pip install pyarrow==16.1.0` (совместим с numpy 1.26.4). В requirements.txt стоит добавить `pyarrow<17`, но файл не менял.

## Команды и время

| Шаг | Команда | Время | Результат |
|---|---|---|---|
| venv + deps | `python3.11 -m venv .venv`, `pip install -U pip`, `pip install -r requirements.txt`, `pip check` | ~3 мин | OK, без конфликтов |
| Smoke | `python -m src.continue_nv --smoke` | <1 мин | `CPU smoke OK specsub_soft 6.232` |
| Корпуса 1 | `python -m src.download_data` | ~10 мин | dev/test-clean + ESC-50, manifest: 60/8/12 дикторов, 3947/578/798 фраз, 1200/400/400 шумов. NSNet2 404 — опционален, не нужен |
| Корпуса 2 | `python -m src.download_phase11` | ~95 мин | train-clean-100 (6.39 ГБ) + SLR28 RIRS_NOISES (1.31 ГБ), архивы удалены после распаковки, data/raw = 12.17 ГБ |
| Корпуса 3 | `python -m src.download_demand` | ~4 мин | 425 ch01 mono WAV, 17 сцен, 163 МБ |
| Подготовка | `python -m src.prepare_bench_v4_real --denoisers specsub_soft` | ~3 мин | train/val/test 2000/280/350 × (N,32000) float32, meta.json совпадает; ASR-набор 60 клипов по 4 с |
| Baseline | `python -m src.continue_nv --run baseline` | ~4 мин | val эпоха 0, см. ниже |
| ft01 | `python -m src.continue_nv --run ft01 --epochs 1 --batch 8 --lr 0.0001` | ~9.5 мин | 1 эпоха (1050 NV-клипов, 132 шага AdamW lr 1e-4, leak 2.5, seed 42) + val эпоха 1 |

Пути результатов: `runs/specsub_soft/baseline/` (config.json, val_0.csv), `runs/specsub_soft/ft01/` (config.json, val_0.csv, val_1.csv, epoch_1.pt). Исходные веса `results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt` не менялись; test не запускался; exp11b не запускался.

## Полнота данных

`data/raw/LibriSpeech` 34636 файлов (train-clean-100: 28539 flac), `ESC-50-master` 2011, `RIRS_NOISES` 61273, `DEMAND_16k` 425. Manifest `data/cache/manifest.json` создан. Бенчмарк `data/cache/bench_v4_real/{train,val,test}`: строки meta.json = 2000/280/350, формы npy совпадают.

## Baseline: val эпоха 0 против Windows (PLAN.md п.1)

| Класс | Mac N/S/SDR | Windows N/S/SDR | Δ N |
|---|---|---|---|
| demand_ambient (DEMAND) | 66.98 / 2.13 / 5.37 | 66.98 / 2.13 / 5.37 | 0.00 |
| esc50_events (ESC-50) | 30.66 / 1.34 / 1.87 | 30.66 / 1.34 / 1.87 | 0.00 |
| loudspeaker_voice | 56.37 / 2.35 / 3.75 | — (в PLAN нет) | — |

clean_gap 27.0 дБ (Windows 27.0 дБ). Расхождение N по всем классам 0.00 п.п. (< 3 п.п.) — перенос подтверждён, причина не расследовалась: разбиение, версии, порядок файлов и масштаб совпадают с Windows.

## ft01: одна контрольная эпоха из exp11c (val)

| Класс | Метрика | Эпоха 0 | Эпоха 1 | Δ |
|---|---|---|---|---|
| demand_ambient | N% / S% / Garb% / SDR | 66.98 / 2.13 / 30.96 / 5.37 | 64.03 / 1.62 / 34.40 / 4.98 | N −2.95, S −0.51, Garb +3.44, SDR −0.39 |
| esc50_events | N% / S% / Garb% / SDR | 30.66 / 1.34 / 67.99 / 1.87 | 28.56 / 1.01 / 70.42 / 1.65 | N −2.10, S −0.33, Garb +2.43, SDR −0.22 |
| loudspeaker_voice | N% / S% / Garb% / SDR | 56.37 / 2.35 / 41.26 / 3.75 | 55.59 / 1.64 / 42.75 / 3.68 | N −0.78, S −0.71, Garb +1.49, SDR −0.07 |
| clean_gap, дБ | | 27.0 | 26.8 | −0.2 |

## Вывод

Конвейер на Mac ARM воспроизводит Windows-результаты точно (N/S/SDR и clean_gap совпадают до сотых) — окружение, данные и веса перенесены корректно, можно подбирать параметры на val на этой машине. Одна контрольная эпоха ft01 (lr 1e-4, leak 2.5) слегка уменьшила утечку речи S (−0.3…−0.7 п.п.) ценой небольшого падения N (−2…−3 п.п.) и SDR (−0.2…−0.4 дБ) и роста Garb% — обмен примерно нейтральный, критерии принятия из PLAN.md п.3 не выполнены. Это ожидаемо для контроля: точка отсчёта для дальнейших опытов получена, исходные веса и test не тронуты.

## Один следующий опыт

По PLAN.md п.2: повторить ту же одну эпоху с усиленным штрафом за утечку — `python -m src.continue_nv --run leak30 --epochs 1 --leak 3.0` при том же seed 42; сравнить с ft01 на val (ожидание: S ещё ниже, риск падения N/SDR на DEMAND; при SDR < 4.7 дБ вернуть leak 2.5). Дополнительно стоит зафиксировать `pyarrow<17` в requirements.txt.

## Что не делалось

Test не вычислялся, exp11b не запускался, веса exp11c не перезаписывались, push и публикация данных не выполнялись.
