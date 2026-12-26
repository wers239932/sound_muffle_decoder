# Sound Only: воспроизводимый независимый evaluator / context bench

**Публичный код:** Sound Muffle Decoder, main `fe16c5b1f9b0c1a5b098466f8ed67589d83eb615`.
Подготовлено на Dot cloud для G5. Репозиторий не изменён; E6, локальные ноутбуки, частный набор и защищённая музыка не использовались. Все синтетические данные — шумовой proxy и искусственные апериодические импульсы, не записанная речь и не реальные шаги. Никакого обучения в этом пакете.

## 1. Что уже фактически проверено

Запуск (Python 3.11+ с NumPy/SciPy; Torch не нужен):
```
python synthetic_bench.py --repo /path/to/sound_muffle_decoder --out runs/context_synthetic_dsp_v1
```
Результаты в `synthetic_results_final/`. Воспроизводятся 224 строки контрольных измерений: calibration 6 уникальных синтетических source ×2 уровня ×2 положения истории =24 парных сцены; dev 8 source ×2 уровня ×2 истории =32 пары; каждый из 4 аналитических выходов измерен отдельно. Одна пара = исходная смесь с реальным для синтетики событием и точно такое же сочетание без него. Уровни события −12/−20 dB относительно локального bed, 128 ms, начало 1.4 s. Событие прошлого в repeat перед 1 s, событие будущего после 2 s; в first прошлого события нет. Оба члена пары имеют одинаковые соседние звуки, речь-proxy, bed и общий gain, без clipping. Тесты не означают generalization модели.

| Контроль | g-plus | g-minus | g-diff | Dev positive / null |
|---|---:|---:|---:|---|
| Oracle | 1 | 0 | 1 | 32/32 / 0/32 |
| Miss | 0 | 0 | 0 | 0/32 / 0/32 |
| Shared fake | 2 | 1 | 1 | 32/32 / 32/32 |
| Prior repeated on both | 1 | 1 | 0 | 32/32 / 32/32 |

Значения gain совпали с ожидаемыми с допуском 5e−5. Идеальный *дифференциальный* gain у shared fake скрывает систематичную дорисовку отсутствующего звука: обязательно измерять оба выхода отдельно. Порог диагностического known-window null обучен только на отдельном oracle calibration, floor 1e−5 RMS; **не калиброванный реальный detector и не FP/мин**. Нельзя считать ноль из 32 доказательством 1 FP/мин. Здесь только раздельные known-window положительные/ложные совпадения.

- Exact sham, post-D target + ±2048 samples, C0 input и C1 future input: побитово неизменны. Режем только за границей target+guard, raised cosine 1024 samples, одинаковая длина/сетка, не перенормируем. Непарная сцена и коллинеарный event отвергаются. Проверен deterministic bootstrap фиксированного seed, не равновесное взвешивание сцен: 9 сцен с +2 и 1 с −2 в двух source дают +1.6 scene mean, 0.0 equal-cluster mean.
- Один короткий искусственный импульс через границу 20 ms: sliding max −20 dBFS vs nonoverlap max −23.0103 dBFS. Публикуются оба показателя; clean p95/max20 nonoverlap по B17, sliding max по Sound Only.
- **Настоящий DSP** из pinned `src/denoisers.py`, не модель: raw target вход совпадает при first/repeat, но denoised target меняется 16/16, median relative RMS .00064634, max .00506134 (0.0646%/0.506%). В искусственном экстремальном raw zero-both 16/16 отличаются, median 3.4687, max 4.2704 relative RMS (диагностический край, не типичный эффект). Post-D swap 0/16, точное совпадение. Поэтому сырой waveform swap до общего профиля шумодава не изолирует контекст декодера.

## 2. Модельный synthetic probe: G5, только inference (готово, пока не выполнено на модели)

Использовать модели уже существующей серии (зафиксированный шаг 600, не выбирать эпоху post hoc). Каждая модель — отдельный маленький блок, новый каталог. В репозитории совместимый `load_phase9_ckpt` (weights_only=True), `target_prediction` (C0 [1,2], C1 [0,2], C3 [0,4] → [1,2]):
```
python synthetic_bench.py --repo . --model runs/sound_only_cuda_s45/C1_600.pt --arm C1 --device cuda --sources 4 --out runs/context_synth_C1_600_v1
```
Модель eval()/inference_mode(). Ограничивать число source при первом smoke, затем увеличить до заранее определённого бюджета. Для каждого source и уровня first/repeat физическая пара present/omitted. `raw_chain_true` и `raw_chain_history_cf` отдельные условия; raw D target ΔRMS и SHA логируются. Для decoder-only contrast `postD_common_true` использует внешний контекст D(raw−) в обоих членах пары (после taper), сохраняя каждый собственный target+guard. Затем sham, контрфактическая история, zero-past/zero-future и раздельные same-split other-source swap past/future. C0 и C1 future должны быть инвариантны на уровне input hashes; output tolerance 1e−7 atol, 1e−6 rtol (ошибка останавливает блок). Не считать изменение края pure semantics; доноры procedural in synthetic. Калибровка порога отдельно на cal источниках, фиксирована для вариантов данной модели, не на dev; по уровню/first/repeat публикуются raw gain, signed errors, local SDR_add, outside RMS, absolute null p95 и парные cluster интервалы. Настоящие FP/min потребуют отдельный непрерывный detector с контрольной экспозицией, а не эти окна.

При необходимости C0/C1/C3 сравнивать относительно уже сохранённых exp11c/Win30k с тем же arm и crop отдельно от сравнения между C0/C1/C3. Численные gate оформлять заранее, не выбирать лучший по synthetic threshold. При отсутствии реального weak event ground truth внешний тест не заменяет.

## 3. Существующий приватный dataset (G5): только read-only validation

Формат `src/sound_only_data.py`: runs/sound_only_s45/{train.npy,train.json,val.npy,val.json}, float32 shape (1600/200,3,64000), колонки x после 4s specsub_soft, s, n. Metadata speaker/file/group/category/key/sha. `private_val.py` проверяет все четыре SHA-256 из `results/metrics/sound_only_s45_data.json`, загрузку только validation массива, train metadata для проверки disjoint input SHA, speaker и noise source. ESC Freesound ID из fold-ID-take-category.wav; одинаковые ID разных takes один cluster. Если настоящее имя/sha не подходит, остановиться, сверить источник, **не выключать** проверку ради прохождения. Это всё ещё не трассировка каждого foreground/RIR crop, не ручная проверка случайных голосов.

PowerShell из корня checkout; подставить расположение этого распакованного пакета:
```
$E = "путь\context_evaluator"
python "$E\private_val.py" verify --repo . --data runs/sound_only_s45
python "$E\private_val.py" run --repo . --data runs/sound_only_s45 --model runs/sound_only_cuda_s45/C0_600.pt --arm C0 --device cuda --batch 8 --out runs/context_eval/C0_600_v1
python "$E\private_val.py" run --repo . --data runs/sound_only_s45 --model runs/sound_only_cuda_s45/C1_600.pt --arm C1 --device cuda --batch 8 --out runs/context_eval/C1_600_v1
python "$E\private_val.py" compare --ref runs/context_eval/C0_600_v1 --candidate runs/context_eval/C1_600_v1 --out runs/context_eval/C1_minus_C0_v1
```
Аналогично C3−C1. Базовые веса exp11c/Win30k: отдельный run с тем же входным arm, не сравнивать исторические 2s пики с новыми 1s пиками напрямую. На 200 сценах (60 repeat /40 impact/30 tonal/20 nature/10 texture/40 clean), отдельно clean RMS, p95, max20 sliding/nonoverlap; шумовые SDR, N/S/G, signed gain и |gain−1|. Purposive donor same category, другой Freesound source **и** speaker, заранее фиксированный seed; при отсутствии донора явная неполная coverage, не заменять другим классом. Для private post-D only true/sham/swap past/swap future/zero past/zero future (не повторный шумодав). Реальные labels событий отсутствуют, нельзя выводить первый/повторный onset из названия ESC. Это диагностическая валидность, а не финальный тест.

`PRIVATE_rows.csv` содержит приватные scene/source/speaker/хеши: **оставить локально, не коммитить и не отправлять наружу**. Для GitHub — `aggregate.json`, `paired_aggregate.json` без приватных строк, digest веса/канонических файлов, SHA исходного кода, версии среды, итоговый вывод. Сравнение строго требует одинаковые scene IDs, source, speaker, target hash, context hash, donor, data hashes. Bootstrap фиксирован seed194509, 4000 реплик; equal cluster mean + 95% percentile interval по noise source (clean — speaker), отдельно sensitivity по speaker. Не считать эти два CI совместным многомерным CI; малое число кластеров и повторы ограничивают точность. Signed gain не monotonic: основной критерий |gain−1|, отдельно signed gain. Для clean — худшая парная дельта и число >1 dB, не только изменение общего максимума.

В этом Dot cloud проверены NumPy primitives, DSP и synthetic controls, синтаксис/CLI adapter. Частные массивы и реальные C0/C1/C3/GPU веса НЕ читались; полный private adapter/model probe ещё не испытан. На G5 сначала verify и малый synthetic smoke, затем одна модель/arm в отдельном каталоге. Не перезапускать training ради evaluator, не открывать E6, не подменять набор синтетикой.

## 4. Интерпретация/приоритеты

- C0 vs C1 меняет край STFT и фазу strided сетки (125 frames mod8 =5); C1/C3 сравнение включает lookahead. Decoder swap одного arm с фиксированной длиной и байтами цели уменьшает этот confound, не убирая ambiguity акустики. C3 не causal.
- Контекст полезен только при росте физического восстановления истинной атаки и отсутствии phantom repeat. Отдельно first/repeat, −12/−20, plus/minus/diff. Предложенный заранее рабочий dev screen: repeat correct vs same-length wrong/sham улучшение gain-error ≥.03 и SDR_add ≥.2 dB оба уровня (cluster CI ΔSDR_add lower>0), причём практическое улучшение также относительно штатного C0 на той же цели; first не хуже −.10 dB / +.02 gain-error; null |gain| p95 ≤ min(.10,C0+.02), outside paired RMS ≤control+1 dB, S ≤5% и рост≤1pp, absolute clean RMS/p95/max ≤exp11c+1 dB и парного контроля+1 dB. Этот screen требует отдельных достаточных real/dev данных, **не вычисляется как автоматически passed** по маленькой синтетике. Для доказательства FP≤1/min нужно дополнительное train/calibration и длительная отрицательная экспозиция; E6 закрыт. 
- Улучшение среднего или одного красивого примера не оправдывает новый масштаб/teacher. Сначала check first/onset/null с размеченными реальными source-disjoint event окнами на dev, затем при необходимости адаптация. Повтор seed и новые источники перед выводом о практическом плато. 

Каждый опыт хранить отдельно: неизменяемый идентификатор данных/веса, код, фиксированные критерии, агрегированная сводка, неположительные результаты тоже. Публикация/коммит — только уполномоченным агентом G5/владельцем и без приватных строк.
