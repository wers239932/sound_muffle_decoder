# B2a: frozen geometry / phase diagnostic (не тренировка, не production gate)

B1 остановлен на min24: eligible 23 физических Freesound ID (69 пар), без READY. Порог не менялся. Доступны только уже использованные development cache 1600/200; отдельного сырого holdout нет. B2a — новая гипотеза, не B1 rescue и не независимая финальная валидация.

## Запуск (два независимых блока)
На разрешённом G5, из распакованного ZIP, имеющийся Python/Torch CUDA/NumPy/SciPy. Pinned fe16c5b: SHA всех 110 src/*.py; если checkout содержит изменения этих файлов, отдельный read-only pinned checkout. C1_600.pt — точные веса, SHA ранее подтверждённого G5 C1@600. Ordinary проверяет val.npy, val.json, train.json по публичному manifest, 200 scene X bytes, группы, physical FS ID и speaker split. train.npy не открывается, fold5 запрещён.

    python -X utf8 -B b2_phase.py --mode ordinary --repo <repo> --data <repo>/runs/sound_only_s45 --model <C1_600.pt> --model-sha <exact_SHA> --out <fresh_B2a_ordinary> --device cuda --batch 8
    python -X utf8 -B b2_phase.py --mode synthetic --repo <repo> --model <C1_600.pt> --model-sha <exact_SHA> --out <fresh_B2a_synthetic> --device cuda --batch 8

Первый блок 3400 входов 2s, второй 9792, всего 13192 inference inputs (batch≤8), no optimizer. Запускать по одному. Не переписывать начатый каталог: при падении сохранить неполные файлы, новый каталог для полного повторения, только COMPLETE.json — завершённый блок. Console log отдельно. Для публичного отчёта aggregate.json, PLAN.json, COMPLETE.json (SHA, числа, no raw audio/identifiers); PRIVATE_*.csv не публиковать. COMPLETE хэширует reports. Никакой ZIP датасета.

## Exact design
C1 stock stride2^3 по времени, STFT hop128. Всегда один исходный 4s cached X (ordinary) или D(raw+/−) (synthetic). Каждый 2s вход x[d:d+32000] содержит одни и те же точные физические 16000:32000. Из full waveform output взять aligned [16000−d:32000−d]; НЕ fixed target_prediction slice.
* native d0 (штатный C1, без future);
* два interior блока d=2048+128k / 3072+128k, k0..7. Они включают 128–248 ms future; ≥2048 sample guard с обеих сторон целевого интервала. Будущий контекст не списываем на фазу.
* fixed0 = first-block k0, same2 = среднее k0 обоих блоков; orbit8 = mean of all eight first-block aligned waveforms, orbit8b second-block replicate. Никакой подгонки phase/ensemble по результатам.

Core 2048:13952 inside aligned 1s убирает край 128ms. Для k0..6: S = avg[RMS(A_k−B_k), RMS(A_{k+1}−B_{k+1})], cross C = avg[RMS(A_k−B_{k+1}), RMS(A_{k+1}−B_k)]. Mean across seven adjacent pairs. Same displacement1024 vs cross896/1152, одинаковое среднее displacement и веса вершин. D=(C−S)/max(RMS(N_core),0.001). Также phase-pattern cosine, within-block spread, native/interior difference, physical RMS. Analytic identity, periodic artifact, smooth drift controls. Основной noisy source-cluster bootstrap 4000, seed194541, equal physical source weight; clean clusters = speaker. Practical screen: noisy mean D≥.02, bootstrap lower95>0, mean C≥.10, C≥1.10S. Это exploratory signal, не доказательство причинности stride: начало/конец контекста и bidirectional GRU тоже меняются.

Ordinary все 200 development scenes, 40 clean. Отдельно N/S/G/SDR/gain, clean absolute dBFS median/p95/worst, per-scene paired worst sliding max. Orbit8 против native, fixed0, same2. Guard для каждого: source-weight mean SDR +.10dB, CI lower>0, S≤+.5pp, ни одна noisy группа SDR хуже−.10dB, clean p95 mean paired ≤+.5dB, worst perclip sliding Δ≤+1dB. Даже PASS не production; native vs interior includes future.

Synthetic fresh seed194539, 24 independent mathematical noise-burst template clusters × first/repeat × −12/−20 dB local bed amplitude; no recorded speech/music. Raw plus/minus exact references, specsub_soft once per raw. postD_common_true: central region plus/minus own D output, same outer context from minus. postD_swap_past: replace earlier context with other source after D; exact target+guard, no second denoising/re-scaling; sham exact bytes tested; C0 input equality only, НЕ actual stock C0 output. raw_chain_true отдельно, D может изменить target bytes. Signed g+,g−,gdiff, null |g−| p95, positive/differential gain errors, addition SDR, outside delta. Null не FP/min. Отдельный stratum candidate vs references: null p95 nonincrease, plus/diff gain error ≤+.02, event SDR ≥−.10dB. Paired source CI on null error and SDR; не выдавать за доказательство реальных событий. No calibrated detector or independent evaluation.

## Stop / next
If ordinary practical screen FAIL, do not launch paired consistency training; synthetic block exploratory only, no post-hoc selection. If PASS, examine synthetic null/positive safeguards and absolute clean. An ensemble win must pass all reference gates. If inconsistent, NO_GO on adoption; measured phase effect is mechanistic lead, not proof of quality.
Prospective next B2c training only if practical phase signal: C1@600 warm start, two seeds × A/B ×180, batch8 = four training clips each with two predetermined phase-shifted 2s views, exact physical target; identical train-only balanced schedule and AdamW/RNG. A ordinary objective both views, B adds only core waveform consistency SmoothL1((y0−y1)/max(rms(N_core),.001),0). Proposed fixed coefficient .05 β=.1; dry train-only gradient ratio .005–.20 before optimizer, no automatic retuning. Evaluate native, orbit and matched individual phases, SDR/gain/clean and fresh synthetic signed +/-/null with fixed threshold; improvement must not sacrifice positive events. Review and lock BEFORE training. No val training, no production/promotion/extension without independent development source library.

## Dot tests
Only synthetic analytic/mocked report checks, no actual Torch/CUDA inference in Dot. test.log and integration.log show exact tests; 7 analytic + full ordinary/synthetic mock reports PASS. Actual G5 outcome requires COMPLETE and local hash readback. Package contains no private data/audio/weights.
