# B6 — наблюдаемая составляющая и физический inverse (synthetic-only, dry NO-GO)

**Итог:** 0 шагов оптимизатора, 0 обученных моделей, не проводилось сравнение качества после обучения. Фиксированное условие допуска к обучению не выполнено. Этот результат относится к коэффициенту наблюдаемой цели и данной маленькой модели, а не опровергает саму идею декомпозиции.

## Вопрос и заранее фиксированные условия

Проверяем, даёт ли явная supervision наблюдаемой составляющей D(S+N)−D(S) более полезную основу для восстановления физической N, чем только supervision N при той же архитектуре. D — stock specsub_soft, применённый ко всему 4s. O включает изменение обработки S из-за нелинейного профиля D; это не независимый чистый шум. Вход модели — первые 2s, оценивается последняя 1s. Никакой записи речи/музыки, данных пользователя, E6, G5, C1 или transfer claim. Фиксированный public repo fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, точные hash всех src/*.py и скриптов проверяются.

Оба плеча A/B — одинаковая 680-параметровая модель: 512/128 Hann STFT, 5 stock признаков, Conv1×1 5→12, два depthwise+pointwise residual блока, выход O=X·M (|M|≤2) и Y=O·H (|H|≤4). Без независимой аддитивной генерации, BN, dropout или time stride. Одинаковая начальная инициализация seed45, AdamW LR1e−3 cosine→1e−4, wd1e−4, clip2, batch4. Общая Lphys = normalized SmoothL1(Y−N)+0.1 Huber signed g+→1/g−→0. B только +0.2 normalized SmoothL1(Ohat−Otrue), A без дополнительного члена. Нормировка RMS floor1e−3, Huber beta0.1. Не меняем weight после опыта.

Источники — процедурные аperiodic broadband noise/impact/modulated noise, не записи. 64 train группы seed194621 и 24 dev группы seed194623, отдельные foreground proxies; train 90 пар (order seed194629), dev 96 пар (24×first/repeat×−12/−20 relative bed). Пары плюс/минус с идентичным raw вне апертуры, c чистым S, точной N, O и q. Clean: all-clean и clean-after-prior, N=0 в целевом окне, O необязательно 0 после предыдущего события из-за профиля D. No waveform files included.

Dry gate before optimizer: exact same initial state and outputs; 8 batches, observation gradient nonzero ≥6; median weighted ratio 0.2·||dLobs(shared)||/||dLphys(shared)|| ∈[.005,.20]; no mutation, deterministic CPU. Time rule preoptimizer choose90/arm when 180×median worst arm ≤240s, else45 if90×worst ≤240s, otherwise no-go. Stop on failed gradient/timing gate; no fallback or adjustment.

Planned continuation (not executed): identical source/exposure/seed schedule, common milestones 30/60/90 or 15/30/45, first-mark catastrophic stop (event SDR_add drop>1dB, null p95 increase>.2, clean worst sliding increase>6dB). Final require observation error ratio≤.85, plus-gain error reduction≥.05 with paired source CI<0, SDR_add gain≥.5dB with CI>0 in each level×history stratum; diff error delta≤.02; null p95 delta≤.01 (absolute .10 diagnostic); outside RMS ratio≤1.10; physical SDR delta≥−.1dB; clean all/after worst paired sliding≤1dB and mean p95 delta≤.5dB. Synthetic-only even if passed.

## Actual CPU dry receipt

Torch2.6 CPU, deterministic, one torch/BLAS thread. 90 train and96 dev pairs generated, 64/24 source groups disjoint, 90/96 foreground identities disjoint. Maximum closure absolute and paired O-difference error 1.862645149e−9 in both splits; closure relative max train2.698398189e−9, dev2.926618918e−9. Signed observable event gain range train .07418–.49463, dev .07185–.36827 (proxy intervention; not recognizability or real transfer).

- Exact A/B state and output parity: PASS.
- Shared observation gradients: 8/8 nonzero. Weighted ratio median **0.26327130998185044**, range .2393969154–.3092198768; all eight above .20. FAIL.
- Timings A .16415/.23299s, B .17224/.16684s; worst median .1985719s. Time rule would permit90/arm, estimated35.7429s (forward/backward timing extrapolation only).
- Dry elapsed21.906s; registered exit2, no DRY_READY, optimizer steps0.
- The training eligibility failure is objective-scale incompatibility under the predeclared gate. There is no empirical post-training advantage/disadvantage and no basis to call this architecture a winner or reject observation supervision generally.

PLAN SHA256 00750c0227a15de155ca9ccc177c75337169f635e9b78b40ffa3646c78affc61.
DRY_REPORT SHA256 c11765dfa1888dd43918e6d878c88528549442ed3baa8a8d3ef3806c546dc28e.
DATA_MANIFEST SHA256 96087db6ee79975d0196bafe7b0981b4cd5a30613e808ad4e588dd71c4cc1253.
Public PLAN.redacted.json masks only the actual execution checkout path as <REPO>; all other plan fields are unchanged. The immutable raw PLAN remains in the original private archive. DRY_REPORT.json and dry.log keep the original PLAN SHA above, NOT the publication copy hash. See PUBLIC_PROVENANCE.json for both hashes; do not use the redacted PLAN in runtime receipt guards. Portable reproduction accepts any exact pinned checkout path.

## Reproduce (CPU)

Dependencies Python3.11+, NumPy/SciPy, PyTorch2.6 CPU; stock repository dependencies as needed. Read-only exact repo checkout at pinned SHA. In a fresh output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b6_run.py prepare --repo /path/to/exact/repo --out NEW_DRY
```

Expected on the same runtime: zero-step parity, median ratio ~.26327, exit2; wall timings and PLAN absolute path can vary. `train-block` requires valid immutable DRY_READY and all source/tool hashes; this run has none. Do not fabricate it or edit gate/weight to promote a failed run. If a future distinct objective with theoretically justified normalization is proposed, preregister it independently and validate with separate fresh synthetic sources before optimizer.

ZIP contains actual code and immutable dry outputs, no private data/audio, no optimizer state or checkpoint (there was no training), no claim about C1 or real validation.
