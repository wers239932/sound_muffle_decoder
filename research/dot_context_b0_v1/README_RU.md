# B0 — frozen Sound Only: причинность контекста и безопасное восстановление событий

**Вердикт: diagnostic NO-GO для масштабирования текущей context-only гипотезы.** Контекст влияет на выход, но убедительного восстановления *конкретной* повторной атаки при сохранении чистого звука не доказано. Это не production-тест и не универсальное плато проекта.

## Что выполнено

- Публичный исходный код `fe16c5b1f9b0c1a5b098466f8ed67589d83eb615`, отдельный checkout `research/dot-context-bench`. SHA дерева 110 файлов src: `1fbbda1f27977a8f032e146b2b067311ba49fd961973db910ec81010a29260fb`.
- G5 KF / RTX 4060 Laptop GPU, Python 3.11.9, Torch 2.11.0+cu130, CUDA 13.0/cuDNN 91900, NumPy 2.2.6. Только inference frozen C0/C1/C3, checkpoint step600 (исходный seed45). Новых AdamW updates: 0. Веса и набор не копировались; оригинальная рабочая папка не изменялась, E6 не открывался.
- Проверка всех четырёх канонических SHA набора Sound Only, 1600 train / 200 val, уникальные входные SHA, отсутствие пересечения train/val speaker и Freesound ID по metadata. Это не полный аудит foreground/RIR lineage. Донора той же категории, другого source и speaker нашли для 198/200, missing: tonal1/30, texture1/10; без fallback.
- CPU synthetic math/DSP positive/omission/shared-fake/repeat-prior controls; oracle 32/32 positives, 0/32 null; shared fake и repeated prior 32/32 null. Raw first/repeat меняет denoised target 16/16: median relative RMS 0.06463%, max 0.50613%; post-D swap 0/16. Raw zero-both даёт экстремальные изменения (not typical audio).
- Все три frozen model synthetic smoke 4 источника/split и full 8/split (32 cal/32 dev пары, 9 вариантов =576 строк на arm, 1728 строк full). Math-only panel содержит 24/32; full CLI требует равные n, заранее согласован 32/32. Smoke входит в полный набор и не независим.
- Все 3 private runs: 1196 строк на arm, 3588 строк всего; true/sham/zero-past/zero-future по 200, swap-past/future по 198. Все 1196 paired identities (включая target/context hash и метаданные) совпали между arm, не только true. C0 all-edits, C1 future-only и sham output invariance прошли. Все 3 cross-arm comparisons выполнены; no real onset labels, no continuous FP detector.

## Private val: физические метрики (scene-weighted, true)

| Метрика | C0 | C1 | C3 |
|---|---:|---:|---:|
| SDR noisy (dB) | 2.2426 | 2.1742 | 2.5934 |
| N (%) | 36.3974 | 36.4912 | 39.4186 |
| S (%) | 2.0947 | 1.5039 | 1.8126 |
| abs(gain−1) | .7430 | .7553 | .7151 |
| clean RMS mean (dBFS) | −56.017 | −60.160 | −60.326 |
| clean RMS p95 across 40 rows | −40.883 | −47.999 | −50.556 |
| clean worst sliding 20ms peak (dBFS) | −22.990 | −32.554 | −23.321 |

Signed gain/error отдельно; N/S не физический процент восстановленного аудио. C3–C0 impact equal-source SDR +.781 dB, 95% bootstrap CI [.327,1.315], gain-error −.0495. Repeat: +.146 [−.150,.466], gain-error +.00383. C3–C1 impact +.492 [.199,.814]; repeat +.245 [−.133,.592]. C3 повышает средний шумовой SDR, но по repeat нет достаточно сильного источникового эффекта.

**Clean guard провален:** C3–C1 худшие paired RMS/p95 внутренней 20ms статистики/sliding peak +11.98/+13.83/+13.62 dB; 11/40,11/40,14/40 строк ухудшились >1 dB. C3–C0 worst sliding peak +8.21 dB, 7/40 >1; C1–C0 worst +12.94 dB, 6/40 >1. C3 swap-future worst sliding peak −20.003 dBFS против −23.321 true. Улучшение средних clean не оправдывает отдельных выбросов.

### Fixed-arm, identical central post-D bytes (true минус edit)

| Arm/условие | Impact SDR Δ dB [equal-source CI] | Repeat SDR Δ dB [CI] |
|---|---|---|
| C1 correct vs wrong past | +.423 [.066,.830] | +.154 [.052,.270] |
| C1 correct vs zero past | +1.320 [.595,2.159] | +.429 [.195,.694] |
| C3 correct vs wrong past | +.558 [.193,1.008] | +.068 [−.053,.186] |
| C3 correct vs zero past | +1.231 [.464,2.232] | +.391 [.195,.619] |
| C3 correct vs wrong future | +.143 [−.030,.347] | +.119 [.010,.243] |
| C3 correct vs zero future | +.607 [.288,.960] | +.265 [.111,.432] |

C0 edits Δ0, C1 future-only Δ0. Repeat gain-error benefit C1 wrong-past .0170, C3 wrong-past .0128 и wrong-future .0130: меньше .03. Zero context существенно меняет поддержку/энергию, а не обязательно семантику предыдущей атаки. Между arm также strided lattice/STFT boundary/BN confounds; C3 использует будущее, causal claim запрещён.

## Synthetic full: present/omitted, repeat

| Repeat true | C0 −12/−20 | C1 −12/−20 | C3 −12/−20 |
|---|---:|---:|---:|
| Event SDR_add (dB) | .743 / 1.698 | 1.800 / 2.880 | 1.022 / .570 |
| Signed gain_diff | .117 / .241 | .213 / .307 | .177 / .245 |
| Absent abs(gain) p95 | .188 / .211 | .223 / .277 | .232 / .296 |

Known-window positives/null C0 24/4, C1 25/2, C3 18/2 из32. Threshold различается по arm (.000381/.000529/.000560 RMS), калибруется отдельно на cal; это **не FP/min и не сравнимый detection leaderboard**. Все repeat absent p95 >.10. C1 correct vs wrong-past repeat SDR_add benefit .00052/.00111 dB, CI crosses zero; history counterfactual .0569/.0257 dB, gain-error .00566/.00245. C3 correct vs wrong-past .00744/−.01463 dB. Zero-past ухудшает C1 −.773/−.425 и C3 −.672/−1.166 dB. Значит не достигнут meaningful trigger (correct vs wrong на обоих уровнях ≥.2 dB и .03 gain-error; positive lower CI). First −20 C3 .506 dB против C0 1.659 и C1 2.916; C3 также не удовлетворяет first guard.

**Решение:** не удлинять просто контекст/число шагов текущей ветки. Нужен независимый dev/calibrator с размеченными onset/absent windows и source-disjoint подтверждение; новые train-гипотезы только с отдельным заранее фиксированным планом. E6 закрыт. Нет заявлений о точном восстановлении шагов, смысла речи или фактических FP/min. 

## Воспроизведение

Из отдельного checkout с CUDA-compatible Python, Git SHA дерева и SHA данных/весов проверяются программно. Указать локальные авторизованные папки:

```powershell
python -B research/dot_context_b0_v1/reproduce_b0.py --repo . --data PATH_TO_SOUND_ONLY_S45 --checkpoints PATH_TO_SOUND_ONLY_CUDA_S45 --out NEW_LOCAL_RESULT_DIR
```

Явный путь Python предпочтителен. Скрипт не запускает обучение, останавливается при занятом GPU, несовпадении SHA или invariant failure. Он формирует CPU analytic smoke, verify, frozen synth4, private val 200, comparisons, frozen synth8, sanitized public_aggregates. Время G5 UTC 26 Dec: synthetic C0/C1/C3 smoke 19:20:38–19:21:54 (~19.53/18.28/19.23s); private 19:22:12–19:23:07 (~12.23/13.10/13.69s); full synthetic 19:23:48–19:25:13 (~27.24/27.27/28.11s). Никаких GPU-тренировок. 

`aggregates/manifest.json` содержит SHA исходников, канонических данных, всех весов и агрегатов, runtime/versions. `collect_b0.py` выполняет независимый локальный identity check и отбор только обезличенных агрегатов. В этом каталоге отсутствуют private per-row CSV, аудио, checkpoints, веса, датасеты, credentials. Полные source IDs и raw reports остаются только локально. `planning/` — зафиксированные предложения, не production thresholds.


### Точное воспроизведение и окончания строк

Хеши исходников в manifest рассчитаны по **сырым байтам рабочего дерева Windows** (включая CRLF; 109 из 110 файлов src совпадают с публичным кодом после детерминированного преобразования LF→CRLF, оставшийся совпадает без такого изменения). На другом checkout Git/autocrlf может изменить SHA при идентичной логике. Для строгого повторения нужен checkout pinned fe16c5b с точно такими же байтами/окончаниями строк, сверенными с `source_file_sha256`. При несовпадении остановиться: хеш-проверку не отключать и не ослаблять, исходный рабочий checkout не менять.

`evaluator/SOURCE_ARCHIVE_MANIFEST.sha256.json` описывает исходный evaluator ZIP, а не состав этой публикации. Три ссылки на `synthetic_results_final/summary.json`, `synthetic_controls.csv`, `dsp_raw_vs_postD.csv` намеренно не включены из исходного архива. Они регенерируются CPU-вызовом synthetic_bench.py (см. README evaluator), а проверенные агрегаты нашей серии опубликованы здесь отдельно. Полный манифест публикуемых файлов — верхний `MANIFEST.sha256.json`.
