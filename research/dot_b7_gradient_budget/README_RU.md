# B7 — наблюдаемая составляющая с автоматическим градиентным бюджетом

Отдельный synthetic-only эксперимент после B6 dry NO-GO. B6 не возобновлялся: fixed auxiliary weight .2 привёл к медиане .2633 выше заранее установленного лимита .20, ноль шагов оптимизатора. B7 не подбирает другой фиксированный коэффициент по B6 или dev результатам: это новая алгоритмическая постановка с ограничением относительной нормы train-only градиента и новыми процедурными группами.

## Фиксация до первого optimizer

- Pinned repo fe16c5b1f9b0c1a5b098466f8ed67589d83eb615; точные src/*.py bytes, tool hash in PLAN. Только CPU, deterministic true, one thread. Никакого G5/пользовательского массива/E6/записей речи или музыки.
- 680 параметров: stock 512/128 Hann STFT и 5 features; Conv1×1 5→12, два depthwise separable residual block, O=X·M (|M|≤2), Y=O·H (|H|≤4). Никакого свободного additive пути. Обе ветви A/B абсолютно одинаковые на шаге0.
- Otrue=D(S+N)−D(S), D=stock specsub_soft full4s. Это наблюдаемая составляющая, включая изменение самой обработки S, а не чистый физический N. Вход первые2s, выход последняя1s. No observation target or D(S) at inference.
- Fresh train 64 mathematical groups seed194651, 90 pairs (order194659), dev24 groups seed194653,96 pairs; disjoint procedural sources and foregrounds. Aperiodic filtered/bandpassed noise and impact templates, no speech semantics. −12/−20 relative bed, first/repeat. Paired raw identical outside 128ms aperture; q orthogonal to foreground/bed. Clean all and clean-after-prior true target N=0; nonlinear D may have O!=0 after context.
- Batch4: matched plus/minus, independent noise anchor, allclean/clean-after alternating anchor. Identical train source/batch schedule, AdamW seed45, LR1e-3 cosine→1e-4, wd1e-4, clip2. Common Lphys = normalized SmoothL1(Y−N)+0.1 Huber(g+→1,g−→0). Lobs = normalized SmoothL1(Ohat−Otrue), RMS floor1e-3, beta.1.
- Both arms compute VJP gphys and gobs (same per-batch process; after weights diverge numerical gradients differ). A applies gphys, B applies gphys+alpha*gobs with detached alpha=min(.50,.10*||gphys_shared||/||gobs_shared||). Shared excludes raw inverse head; aux cannot touch it directly. Strict finite positive norms and effective≤.10+1e−6, cap prevents singular huge alpha. No dev scale selection, no alpha differentiation, no dynamic retuning after dev. Check explicit merged VJP vs direct detached-scalar VJP with relative L2≤1e−6 + elementwise rtol1e−5/atol2e−6. All steps and effective ratios saved in checkpoints. Interpretability at final requires median effective≥.005, ≥90% B steps≥.005.
- Dry: strict forward/output parity, data closure ≤1e−6, 8/8 nonzero obs grads, median effective≥.005 and ≤.10+1e−6; timing rule 90/arm if 180*worst_median<=240s, else45 if 90*worst_median<=240s, else NO_GO. No optimizer on dry failure.
- Locked first milestone catastrophic stops: any event SDR_add B−A<−1dB, null p95 increase>.2, or worst clean paired sliding increase>6dB. Final require observation error ratio≤.85, plus gain error Δ≤−.05 and source bootstrap upper CI<0, SDR_add Δ≥.5dB and lower CI>0 in all4 strata; differential error Δ≤.02, null p95 Δ≤.01 (absolute .10 reported), outside RMS ratio≤1.1, physical SDR mean Δ≥−.1dB per stratum, clean worst paired sliding≤1dB and mean p95 Δ≤.5dB. Bootstrap seed194667,4000 resamples by source. Interpretation synthetic-only, one seed screen; no production_pass even if all pass.

## Reproduction

From exact repo checkout (Python, NumPy/SciPy, torch2.6 CPU), no user cache:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b7_run.py prepare --repo /path/to/pinned/repo --out NEW_RUN
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b7_run.py train-block --out NEW_RUN --stop 30
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b7_run.py evaluate --out NEW_RUN --step 30

Only when the actual immutable first gate is continue, run next planned block, then final evaluation as specified in PLAN. For horizon45 substitute15/30/45. Do not change model/weight/gates/seeds to rescue. Read logs and checkpoints; PLAN records actual repo path in private original, portable reproduction accepts --repo. No raw waveforms in archive.
