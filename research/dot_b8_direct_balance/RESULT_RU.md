# B8 — фактический dry NO_GO, 0 optimizer
B8 не дошёл до обучения/сравнения качества. Не открывались internal audit или DEV, нет checkpoint, не создан DRY_READY. Зафиксированный PLAN SHA3ca727678ca4c56efa58cddee4cc625a8090296beabaea4e5bc28626c8517a23; PREREG SHA9a4b48877c6adc878e4cf77d17db127779797b4e63056fb1b85264cc3f009f9e. 
   
Actual fresh fit96 pairs/48 sources, exact closure max abs 1.862645149e−9, max rel2.730076083e−9, paired O difference max1.862645149e−9. All A/B/frozen-anchor initial outputs and model state parity byte-exact. Train-only spectral anchor min.10 max1 median1, 57 bins lower and178 upper. Common physical scale r0=.014004527609857789, representative factor14.0 vs A .001 clean floor. Actual gradient dry8 batches per arm, all finite and positive; ratio clean gradient norm / all restoration gradient norm:
   
| Median (8 batches) | A old normalization | B fixed common scale |
|---|---:|---:|
| Restoration gradient norm | .2133421 | .2138741 |
| Clean gradient norm | 47.26168 | 3.144989 |
| Clean/restoration ratio | 205.42446 | 13.52312 |
| Range ratio | 91.742–523.859 | 6.220–35.539 |
| Noisy loss contribution | .179812 | .179959 |
| Clean loss contribution | .438618 | .022751 |
| Event loss contribution | .173067 | .173067 |
| Outside contribution | 2.5284e−8 | 2.5284e−8 |
| Initial median gdiff | .073410 | .073410 |
   
B reduces gradient ratio by ~15.19× but still 6.76× above fixed maximum2; all8 B ratios >2. Rule B median ratio in [.05,2] fails, registered exit2, no optimizer or rescue. Dry actual23.674s, worst median step .34268s; timing rule would allow96/arm, estimate65.795s (forward/backward only). This is a particularly useful negative result: replacing the clean normalization and using the new direct bounded carrier **does not alone** balance gradients at initialization. It is NOT a measured B8 neural model-quality result, not proof direct architecture cannot learn. Fit/high-level anchor itself is non-oracle population estimator but not a trained model winner; initial differential gain .0734 median on first8 fit examples, not adequate recovery claim.

Raw hashes: ANCHOR.npy 6e7dea3a4809dddc4dfa24d10e8745c0d4a3416717ae25273f2a9b8610dd6e11; ANCHOR_REPORT 09c52294c8d4951a2a5cd2ad1278f0620c90c5c923220f603ebfdbdf351ff7e2; FIT_MANIFEST bde9816ddc5f1c715bb9c79c5d5cfd7d0343a7bf0c9abd28b15bc74215a4b393; DRY_REPORT 94c316c39f5c053ed1c779122dc1bfac246e643b811f206e6fc6d4dee8d146ed.
   
Reproducible CPU preflight from exact pinned repo (fe16c5b1f9b0c1a5b098466f8ed67589d83eb615) and dependencies as B7:
   
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b8_run.py prepare --repo /path/to/pinned/repo --out NEW_DRY
   
Expected byte parity, near-identical gradient ratios, exit2. Timings/absolute PLAN path may vary. Do not fabricate readiness or edit old plan. No speech/music data, C1, E6 or real transfer claim.
