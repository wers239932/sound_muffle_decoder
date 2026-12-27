# MetricGAN+: прямая нейросетевая оценка обратной спектральной маски (B101)

Цель — восстановить исходную смесь, не отделять речь; одна итоговая запись Y + семейство D. Штатный MetricGAN+ 16k, неизменённое подавление, peak normalization, frozen Apache 2.0 checkpoint revision a196ce26b3bdace6fa1d819017584bdbcce462a8, SHA256 147bfb866bac8264603546e035bf283370e716ed2f4b7412d308d2bcee88304f (https://huggingface.co/speechbrain/metricgan-plus-voicebank/tree/a196ce26b3bdace6fa1d819017584bdbcce462a8). 

## Представление и потолок

STFT(unit(Y)), шесть Y-only признаков (log magnitude, относительная энергия по временной оси, локальный spectral notch, neural family mask на каноническом RMS .025, log-frequency, frame energy). Положительная амплитудная поправка в [.25,12], известная фаза Y, ISTFT, наблюдаемый RMS сохранён. FIT target — стабильная log ratio амплитуд STFT(unit(X))/STFT(unit(Y)), floor от спектра Y. Энергетическое взвешивание, angular waveform loss, лог-маска MSE. Сравнение ridge и одного depthwise-separable TF CNN (793 параметра). Не используем истинный X/маску/peak на inference; известная истинная маска нужна только для teacher/oracle. Восстановление оригинальной громкости не заявляется.

16 реальные FIT диагностические случаи (noisy12, clean4): медиана шумных same-RMS e(Y)=66.65%, frozen V1 51.15%, oracle истинного applied log-mask и pre-peak масштаба 26.82% (80.67% исправленной квадратичной shape ошибки), oracle истинной magnitude поправки 19.54% (90.84%), oracle phase-projection 19.24% (91.20%). Это инженерный недостижимый потолок, не Y-only оценка. Прямая mask-параметризация способна хорошо приблизить X при известной цели; главный открытый вопрос — оценить нужную поправку без X. Gate пройден, разрешена одна малая тренировка.

## Протокол

B73 fold1, old TRAIN-only FIT128 (96 noisy/32 clean), CAL24 (16/8), внутренний OOF40 (30/10), все физические, авторские и речевые группы разделены. Одна реальная запись на пример, треть native, треть quieter pre-D RMS [-48,-35], треть normal [-33,-18], общий clip-safe gain. Штатный D не ослабляется. Никакие B94/B99/AMI/VAL34/OPEN_DEV и внешние TEST не открывались. Ранее V1 fold1 FIT больше (соответственно не matched training budget к CNN); CNN и ridge один и тот же FIT. CAL selects epoch 6 of fixed 6, no OOF tuning; CAL median same-RMS square correction CNN25.61%, ridge23.08%. FIT/CAL79.6s, OOF19.6s one CPU thread, local frozen SHA256 dbaf1e0d52aa8bcfe10cda8c4d3de5b80b3d58b186394fdbd03cda90563d41df. Внутренний OOF не независимый внешний физический корпус.

## OOF

Пользовательская метрика e(Z)=||rms(X)/rms(Z)*Z−X||/||X||, положительный gain только для оценки. Медиана по сценам доли исправленной квадратной ошибки 1−e(Z)^2/e(Y)^2, не отношение независимых медиан.

| n30 noisy OOF | e(Z), % | median исправленной same-RMS квадратичной ошибки, % | SI-SDR Δ dB | severe |
|---|---:|---:|---:|---:|
| Y | 79.79 | 0.00 | 0 | 0 |
| V1 | 62.31 | 24.58 | +2.16 | 6 |
| V1 + diagonal locked1 | 64.28 | 27.41 | +2.24 | 6 |
| Ridge | 69.26 | 26.30 | +2.18 | 0 |
| Tiny CNN | 69.74 | 31.72 | +2.54 | 0 |

Paired median CNN−V1 gain +1.00pp [−11.25,+33.60]; vs locked1 +1.19pp [−7.99,+28.95]; vs ridge +1.39pp [−1.00,+10.10]. Does NOT meet predeclared ≥3pp with source-group CI positive. Both direct ridge/CNN improve 30/30 noisy, 0 severe vs 6/30 for V1+diagonal. This is an important reliability gain but not higher demonstrated overall accuracy. Raw RRMS Y181.47%→CNN170.34%, level MAE9.17dB unchanged by shape-only.

| OOF input level | n | same-RMS Y / V1 / Ridge / CNN (%) |
|---|---:|---:|
| native | 10 | 87.63 /71.25/71.09/72.18 |
| quiet | 10 | 84.47 /91.82/76.94/75.09 |
| normal | 10 | 66.44 /53.28/56.27/53.85 |
| clean | 10 | 52.78 /39.86/47.27/44.82 |

Quiet only: paired CNN−V1 +47.99pp [10.58,70.33]; 10/10 improve and 0 severe vs V1 4/10 improve and 6 severe. Ridge equally robust, CNN-vs-ridge quiet paired gain only about .1pp with uncertainty. Native/normal no clear gain over V1. Clean controls CNN9/10 shape improves and zero severe vs one severe in V1 and ridge; but median error worse than V1. Do not promote CNN globally. 

Oracle ceiling much larger than learned gain: representation is not the bottleneck in this bounded test; estimation from observed Y still uncertain. Could use a cautiously calibrated Y-only expert selection rather than always CNN, but no tuning on these OOF cases and no new external claim. 

## Local reproduction

Use existing pinned official model pointer and verify hashes, prior metricgan_core.py + metricgan_shape_core.py and their requirements. Public direct_core.py defines features, bounded positive mask, Ridge/TinyMask, teacher and angular loss. Prepare authorized local 4s mono real input WAVs and manifest with columns wav,speaker,noise_source,noise_creator,scene; independently balance FIT/CAL by native/quiet/normal pre-D gains; keep TEST physically sealed. Run train_metricgan_direct.py --fit local_fit.csv --cal local_cal.csv --model-dir official_model --out-dir private_local_models --authorized-real-nonmusic. Load local CNN state (weights only) and call predict(n,model,y). Never ship source audio, true masks, labels, donor IDs, trained inverse weights or calibration state. All aggregate reports here are descriptive; no new model promoted.
