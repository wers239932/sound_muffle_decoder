# B7 — фактический результат, 1 seed, CPU synthetic-only

**NO_GO, 180 реальных AdamW updates (90 A + 90 B), 9/29 финальных критериев не выполнены, 0 catastrophic.** Оптимизация завершена на фиксированном горизонте, продолжения/выбора другого checkpoint/seed нет. No production_pass.

## Engineering

Fresh 90 train pairs/64 source groups and96 dev pairs/24 independent math source groups, distinct foreground; actual closure max abs train1.862645149e−9/dev3.725290299e−9, relative max2.648122e−9/2.672465e−9. Paired O difference max1.862645149e−9 each. Dry exact same state/output; all8 nonzero grads and median effective .10. A explicit VJP bitwise same as direct, B relative L2 6.747267e−7 and4.940795e−7, allclose under preregistered scale-aware thresholds. Actual dry25.10s, timing rule fixed 90/arm estimated46.77s compute (not end-to-end). All checkpoints30/60/90 exact SHA/receipt/optimizer AdamW state and scheduler steps, same batch SHA/LR/RNG histories. B trained effective ratio .10 on all90 (within float64 rounding); alpha .00772031–.21735028, no cap activation. A/B final weight relative L2 difference .00270407, max abs .00296524. Clip fractions A45.56%, B47.78%.

PLAN SHA 8f806b6e5d74206e44b6fef1888d3f4a19949a8bd0bf0d18ef08520cd6057476; DRY_READY ef9d5ef896c47e86ffce26435c4d7596224df5b7cddde00958b708cc9c03f782.
A90 SHA 429e7d8989aa18310617d8f99bf7ab596e318c29c718a094672dd2e7b0f6a4e0.
B90 SHA a5f9b8f8c24122e7bea0b57484b371cf917cef78a70d0a87ef05b8f608298b3a.
Complete eval SHA 45ab6c7dc124d8998aab0172ac151ee6a1ca4feb47b08d1ae4b9b96f8c076fde; GATE SHA791e2d0af761bd8f3e50003d1940ede9c08a7ec3a825a1341397ae2171e8c0b7.

## Quality on held-out procedural sources only

At first mark30, no catastrophe, permitted continuation; observable normalized loss ratio B/A1.0000253, plus and SDR differences ~1e−5/~1e−4dB. No step60 quality evaluation (checkpoint only). At final90:

| Event stratum | Mean gdiff A | B | D raw observable gdiff | Δplus error B−A | ΔSDR_add dB B−A | null p95 A→B |
|---|---:|---:|---:|---:|---:|---:|
| −12 first | .0022685 | .0022446 | .181571 | +.00002547 | −.00020697 | .001068→.001040 |
| −12 repeat | .0022247 | .0022012 | .145273 | +.00002700 | −.00020404 | .000948→.000928 |
| −20 first | .0021213 | .0020997 | .152769 | +.00002294 | −.00018691 | .002014→.001972 |
| −20 repeat | .0020944 | .0020728 | .142996 | +.00002979 | −.00018715 | .001624→.001566 |

Source cluster paired95% CI excludes zero in unfavorable direction for plus error and SDR_add all4, but magnitudes negligible and well below practical margin. Absolute target event waveform SDR_add only .0180–.0197dB, physical SDR about .012dB, essentially near-zero outputs, not useful recovery. Positive gain ideal1, differential gain ideal1. Observable loss A .68860892982, B .68861093309 ratio 1.0000029091609273 (required≤.85). The four plus and four SDR_add criteria all fail, plus observation ratio fails. Remaining20/29 checks pass; no catastrophe. B outside ratios .9856–.9880, null p95 tiny, clean all/after worst paired Δ−.0432dB, mean p95 Δ−.2126/−.2128dB; absolute worst sliding A−65.984/B−66.260dBFS. Quiet output is not a recovery success.

## Scientific boundary

Gradient-budget implementation passed; the small 680-param observation→physical bottleneck with this shared objective and finite scratch budget **did not** recover the target usefully. The auxiliary did not materially improve the intermediate objective and did not preserve events; do not choose B7, repeat seed, increase budget, or tune coefficients based on these dev results. Raw observed intervention carries a nonzero signed target gain, but model emits ~.002. Both arms shrink substantially between 30 and90; the quiet-clean result is a classic near-silence tradeoff. This does not identify which of common physical objective, data proxy, local receptive field, multiplicative carrier or short horizon is causal; cannot conclude all observation-supervised architectures fail. No C1, real environmental/speech data, speech intelligibility, test/E6, distribution transfer, or production claim. Actual private checkpoints have all optimizer and history states; public archive excludes weights and local runtime paths and keeps exact metric receipts and original-plan SHA as provenance.
