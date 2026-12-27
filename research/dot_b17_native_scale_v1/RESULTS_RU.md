# B17 — масштабирование классификатора, matched A/B, реальный запуск G5

Проверенная регистрация: один seed45, 493 214 параметров (residual CNN 3→32→48→64→96, BiGRU64, attention/mean/std/max, coarse6 + fine23), одна ARCH и инициализация, одинаковые 2000×24 сбалансированные позиции на A/B, AdamW .001→.0001, WD=.0002, clip2; A только исходный X, B фиксированная аугментация при тех же метках, steps250/500/1000/1500/2000. В обоих случаях input — обработанный X, не скрытый raw N/S. Для B банк построен из уже существующих 962 FIT base rows, других FIT foreground speakers, stock D; никакого нового physical-source holdout, CAL/DEV waveform при создании банка или E6. 32/32 replay, max rel9.37e-8, max abs1.19e-7, feature max7.75e-7. Ветка8 выбрана исключительно фиксированным timing. 7649/7696 приемлемых вариантов (99.39%); 30 speech_activity,17 target_noise_floor, все6 strata >75%, 47 invalid zeros, independently rechecked all7649 target+feature digest pairs. Банк 202.313s, CPU only. 240 прежних speaker groups donor, не дополнительные независимые источники. B41 980 augmented +6020 original exposure in 48 000 positions; A48 000 original. No raw bank published.

Фактически выполнено 4000 оптимизаторных обновлений (A2000/B2000) и **одна** фиксированная оценка после обеих final receipts. Перед оптимизатором 4/4 CUDA deterministic repeat, batch0 одинаковый input/order, batch1 B3 AUG vs A0. GPU max637MiB, max71°C; A loop65.0s/B65.4s; total supervised ~170.89s, без перезапуска/догоняния после ошибки. Предшествующий code snapshot и полный цепной набор SHA receipts сохранены; независимый аудит финальных метрик на private rows выполнил повторный расчет всех четырех bootstrap CI без model execution, exact match.

## Фактический результат

| Metric, old strict creator DEV143 | A | B |
|---|---:|---:|
| Accuracy | 55.24% | 68.53% |
| Row macro-F1 | .471701 | .627872 |
| Source-equal macro-F1 | .450283 | .609044 |
| Balanced accuracy | .457715 | .618967 |
| Top-2 | .755245 | .846154 |
| Raw clean false-type rate | 11/40 | 4/40 |
| Noise vs none AUROC | .799515 | .913592 |
| Fine strict56 top1 / top2 | .392857/.625 | .482143/.732143 |

Delta paired source-equal macro-F1 +.158760; source CI [.039037,.269598], crossed source×speaker [.004024,.307667] (1459/1500 valid), +.03 guard PASS. Clean raw FP delta −.175 PASS. Full DEV200 row accuracy .515→.640, row F1 .452348→.594719. Original FIT resubstitution row macroF1 .999239→.941707; FIT-to-strict gap .527538→.313835. Это подтвержденный внутри текущего viewed development сигнал уменьшения memorization и практического выигрыша B по сравнению с matched A, **не независимый тест и не доказанное обобщение**. Одно seed, старый многократно просмотренный DEV, 8 speech-speaker clusters; lower crossed CI едва >0. Historical B13 X secondary strict source-equal delta B +.201133, crossed CI [−.004385,.354617] (not separately significant). 
**practical_B_gain_signal=true; CAL threshold отсутствует и у A, и у B; usable_development_signal=false; production_pass=false.** CAL B max precision при coverage≥.5 = .69863 (нужно .90), T2.0, threshold None, abstain all. Нельзя выдавать топ-класс за установленный шум или уверенную вероятность. Fine exploratory only, без отдельной калибровки. Независимый подтверждающий реальный тест/порог ещё нужны.

## Артефакты и воспроизведение
code/ содержит exact native B17 prospective package (MANIFEST исходного code snapshot), reference_b13_r1/ exact dependencies для original X feature/metadata/report. run/ содержит exact PLAN/READY, BANK_READY/audit, DRY/RECIPE, supervisor receipts, all10 milestone checkpointer receipts, aggregate/COMPLETE. BANK_PLAN_PUBLIC_SUMMARY хранит агрегаты и SHA оригинального приватного BANK_PLAN, без per-row source/speaker IDs. Historical private row SHA и большие X/feature bank SHA сохранены, сами данные намеренно не опубликованы. No private WAV/model weights/arrays/IDs here. Для воспроизведения требуется точный существующий B13 private preflight/cache + stock repo, фиксированные PLAN/order/donor/split/feature hashes из run/PLAN; см. original code/README_RU.md, no relaxed guard. Новый isolated run only, CPU feature bank, CUDA deterministic dry, отдельное разрешение optimizer needed. 
Owner-private ZIP содержит exact A/B final checkpoints со state/optimizer/history, все10 milestone receipt, исходный BANK_PLAN/diagnostic rows, private evaluation, ordered slot plan/mask, exact source B13 prereg metadata и same public reports; промежуточные веса остаются в исходном G5 run, exact SHA в receipts. Large derived X/feature arrays deliberately kept G5. No raw waveform. Inference: reference_b13_r1/b13_features.py feature(X16000[None]) -> [1,3,64,101], b17_core.build_model(torch) + checkpoint['model'] strict, model.eval(), raw coarse/fine logits only. No fitted extra normalization; exact registered fixed spectral feature representation. Do not automatically predict or use a confidence cutoff (CAL failed).
