# B9 — фактический результат: 96/96, capacity NO_GO, DEV не открывался

**192 реальных AdamW updates, одна matched seed45 пара, финальный capacity exit2.** Ни A, ни B не установили достаточную способность восстановления. Нет DEV_READY и папки DEV. Нет дальнейшего обучения, new seed или выбора лучшего эпохи. 
   
## Engineering receipts
 
Exact pinned repo fe16c5b1f9b0c1a5b098466f8ed67589d83eb615. Dry/optimizer identical pipeline; A/B/frozen anchor initial parity exact. Initial fresh fit96/48 groups, r0=.013996427765036006, spectral anchor [.10,1] (56 lower,177 upper); no internal audit/DEV before final capacity. Dry raw clean/restoration ratio15.42140516 both, B capped effective .5 all8, cap active8/8. Explicit gradient merge A bitwise direct scalar VJP; B relative L2 5.35576e−7/2.85347e−7, max abs7.45058e−8/1.49012e−7, locked allclose parity pass. Timing rule worst median.652742s, estimates125.326s for96/arm, dry actual27.982s. All checkpoint optimizer/scheduler and matched exposure/LR/RNG verified.
   
Actual B96 effective ratio .5 on all96 (float64 roundoff), raw clean/restore median7.90882, λ median .0632432 range .0199964–.456190, cap active96/96. A raw/effective ratio median1.11377, λ=1 always. Gradient cosine median A−.87703/B−.43167, merged gradient norm median A.582793/B.295051, global clip activated 6.25% A /1.0417% B; raw-gradient cap is not a guarantee of actual AdamW step ratio. Train mini-batch gdiff median first12/last12 A .06275→.06853, B .06689→.09936. A/B trained parameter relative L2 distance .0990319, max abs .0783003 (anchor excluded). 
   
PLAN SHA02ff31e95fccb091bcaaa3fd6a64dcf29017dff73b0bd9ea3f2cbe29bef2f4e3.
DRY_READY SHA1bdf7ab3eb84f20d7979c4fa38695a8f162b22881a34117cf880105577f41899.
A96 SHA12b6f8211404ba0e7952c93592c68cd576535df15828af51683c99a6192c9efe.
B96 SHA d7381fbd0ca8dcda5efa932c0640f752b1e7057aa4b278b95c40c458e3a0d0ac.
Final capacity GATE SHA31471183cfc5377849ca52ab550c2d25757e06a69b2dec0bde440c23ebbde6e3; COMPLETE SHA55ea75597abbf4d5d3f07b4059700e81cbacd3e6652daf717fd1663602b3586b. 
   
## Final fit/internal audit, no DEV
   
96 fit pairs/48 source groups; internal TRAIN-only audit64 pairs/16 independent mathematical groups. Rows for anchor/A/B, plus/minus and both clean kinds. DEV24 prereg source groups not materialized. This is not an independent real recording dataset.
   
| Panel/method | Mean gdiff (target1) | SDR_add dB | Physical SDR dB | Mean plus error | Worst clean sliding dBFS |
|---|---:|---:|---:|---:|---:|
| Fit anchor | .065002 | .54728 | .27145 | .93560 | −39.269 |
| Fit A | .055418 | .46075 | .31303 | .94621 | −51.540 |
| Fit B | .088403 | .74656 | .41156 | .91102 | −39.430 |
| Internal audit anchor | .069526 | .58317 | .27792 | .92923 | −38.740 |
| Internal audit A | .061731 | .51342 | .31442 | .93806 | −52.996 |
| Internal audit B | .094184 | .79406 | .41428 | .90565 | −42.033 |
   
B benefits over A: fit gdiff+.032985, SDR_add+.28581dB, physical SDR+.09854dB; internal audit +.032453, +.28064dB, +.09986dB. But absolute B gdiff only .0759–.1061 across strata/panels vs required .30; SDR_add .639–.889dB vs2; physical SDR .4006–.4330 vs1. Both panels B improvement relative to anchor only +.0211–.0263 gdiff vs required .10 and +.1769–.2255dB SDR vs .5. All four strata fail required plus-gain error and six recovery checks. B source-max null p95 .01388–.07194 (passes≤.10); fit worst individual |gminus|.14397 (not p95 gate), audit max .08089. Outside relative RMS means .0028–.0048 pass. Fit B absolute clean worst−39.430 fails−40 by.570 dB; cal B−42.033 passes absolute. A clean ~12 dB quieter; no false-event or perceptual claim. Per-arm/panel gate checks 36, failure counts A fit24/audit24, B fit26/audit24. Internal audit independently follows same direction but fails capacity. Source-level GATE preserves all strata and bootstrap deltas to anchor; exact synthetic rows provided.
    
## Interpretation and stop
    
B9 addresses the actual dry class dominance and demonstrates a real optimization contrast, unlike B8 dry no-go. Capped gradients increase weak intervention recovery modestly and reliably across the small fit/internal synthetic groups, but recovered amplitude remains far below meaningful floor, physical restoration still weak, and clean trade-off not solved. This is not a meaningful quality win. Stop this tiny direct model under the fixed budget; do not blindly extend or retune clean cap from these results. Could be inadequate model/receptive field, data proxy, optimization horizon or observation limits; pilot does not identify which dominates or prove all direct architectures impossible. Future genuinely separate work needs valid independent data, meaningful positive restoration baseline, and explicit safety. No DEV used, no real transfer, no intelligibility claim, no E6/C1/G5. No production_pass.
   
## Reproduce
 
Exact repo and public source code, CPU one thread:
   
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b9_run.py prepare --repo /path/to/pinned/repo --out NEW_RUN
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b9_run.py train-block --out NEW_RUN --stop 48
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b9_run.py train-block --out NEW_RUN --stop 96
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B b9_run.py capacity --out NEW_RUN
   
Use actual locked horizon if timing differs. Expect capacity NO_GO and no DEV_READY; do not run DEV or alter the gate. Private ZIP includes checkpoints and exact ANCHOR.npy; public copy omits binaries/local runtime path and preserves all synthetic rows, prereg, numerical receipts, training histories and original SHA provenance.
