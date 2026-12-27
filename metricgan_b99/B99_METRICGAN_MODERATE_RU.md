# MetricGAN+: более слышимый фон в обучении (B99)

## Что проверили

Изменение состава TRAIN без изменения его бюджета, доноров, архитектуры либо штатной силы подавления. Последняя постановка пользователя: фон должен нормально слышаться, а не обязательно быть громче речи. Поэтому исходные номинальные SNR −5, −2, 0, +6, +9, +12, +15, +18 dB сопоставлены с −3, +3, 0, +6, +12, +3, +6, +8 dB. Реальные ранее разрешённые записи речи/немуз. бытового фона, цифровое смешивание, не генерация звука. 

Два одинаковых FIT бюджета: 228 сцен (184 noisy/44 clean, одни и те же 22 диктора/23 физических фоновых записи), 138 пар изменены; в augmented 115/228 умеренно слышимый фон +3..+8dB, 46 stress −3/0, 23 quieter +12, 44 clean. Целевые уровни совпадают; из-за предела пика фактическая парная разница RMS уровней median приблизительно 0dB, p90 0.57dB, max 8.03dB, без clipping. Это не строго идентичный фактический RMS для каждой пары. CAL 76 независимых сцен (64 noisy/12 clean, 6 дикторов/8 физических фонов), общий для обеих моделей. 

Обе используют неизменённый Shape core, angular loss и ровно один регуляризованный дополнительный native re-render, выбранный ранее B94 CAL. Официальный MetricGAN+ 16kHz frozen, native peak normalization, pinned upstream revision a196ce26b3bdace6fa1d819017584bdbcce462a8 (Apache-2.0, https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8), checkpoint SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f. Закрытое состояние обеих MG моделей и CAL зафиксировано до первого чтения TEST, SHA256 e14b020302e84c482a7f05c7920fa00ac1bb35027afc8d3ab56f3210c6f58eae. FIT/CAL 121.2s, TEST 69.5s, one CPU thread. NR family also froze before shared TEST. No retuning. 

Prospective TEST 64: 40 шумных сцен (по 8 SNR −10/−3/0/+3/+6/+8/+12/+18 из 5 новых физических записей фона/авторов), 24 clean, 12 новых дикторов. Независимые от ALL historical и ранее зарезервированных доноров; 5 фоновых групп ниже запланированных 6 после строгого отбора, не заменялись. Это новые реальные отдельные стемы, не физически одновременно записанная смесь. Разные SNR одной записи считаются повторными наблюдениями; вывод только пилотный. 

## Результаты

Точный same-RMS относительный waveform error, только в оценке: e(Z)=||rms(X)/rms(Z)*Z−X||₂/||X||₂. Положительный gain, любое простое увеличение громкости оставляет e прежним. Доли ошибки median по сценам: 1−e(Z)^2/e(Y)^2. Абсолютный уровень и raw RRMS отдельно. 

| TEST stratum | n | Native Y e % | Standard TRAIN estimate e % | Audible-aug estimate e % |
|---|---:|---:|---:|---:|
| +3/+6/+8 (primary moderate) | 15 | 82.65 | 68.35 | 68.48 |
| −10/−3/0 (stress) | 15 | 86.5 | 75.8 | 75.6 |
| +12/+18 (quieter) | 10 | 63.2 | 46.4 | 46.2 |
| All noisy | 40 | 81.8 | 69.0 | 68.8 |
| Speech-only | 24 | 48.2 | 42.0 | 41.6 |

Paired moderate difference rather than difference between marginal medians: e(Standard)−e(Aug) median +0.20pp [−0.013,+0.356]; median squared correction gain +0.46pp [−0.024,+0.968] grouped bootstrap intervals. Below precommitted +3pp, interval includes zero. Both 15/15 improve, 0 severe; SI-SDR +2.93/+2.99dB, true-scale RRMS approx 348→339% in both, level MAE 10.06dB unchanged by shape-only. This large raw error is due importantly to native peak normalization, real level NOT recovered. All 40 noisy improved in both variants and none severe; +.39pp paired squared correction gain CI crossing zero. Clean controls 23/24 improve, 1 severe in each. Old B94 mixed+1 (456 FIT examples, comparator only) moderate e 67.73%, 15/15 improve, 0 severe. We do not choose new model/depth based on TEST.

CAL moderate40 likewise had no material change (paired gain +.3pp squared correction; no severe harm-rate change). Both CAL trust bins accepted all in both variants. This empirical calibration is not an inverse certificate or evidence of generalization to jointly recorded rooms.

**Conclusion:** more audible examples in otherwise identical 228-scene FIT budget did not establish meaningful advantage. Keep existing B94 model, do not chase gains by tuning the prospective TEST. No new evidence of exact recovery or absolute-level recovery. Native D unchanged, Y-only inference, reference used for evaluation, not playback or training leakage.

## Reproduction

Use prior public source metricgan_core.py, metricgan_shape_core.py, metricgan_iterate.py, metricgan_b94_calibration.py, pinned official checkpoint and requirements, local authorized genuine nonmusic records. Construct paired manifests CSV wav,speaker,noise_source,noise_creator,scene for both standard and audible mixtures with identical source identities. Select new CAL and sealed TEST donor groups via independent steward. Run:
 
python train_metricgan_moderate.py --standard standard.csv --audible moderate.csv --cal cal.csv --model-dir official_model --out locally_fitted_models.json --authorized-real-nonmusic

For local inference unpack desired Shape state, call predict_one_rerender(h,y); keeps observed RMS, returns prior amp and observable risk for CAL-only trust. Calibration and results follow immutable LOUD_TRAIN_PRE.md. Public snapshot contains no donor IDs, manifest fingerprints, learned/calibration state, official model binary, recordings or personal data.
