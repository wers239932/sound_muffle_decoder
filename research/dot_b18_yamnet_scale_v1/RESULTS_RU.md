# B18 — YAMNet scale, matched A/B, actual G5 CPU

**Фактически выполнено, NO_RELEASE.** Те же 962 FIT, CAL138, старый viewed DEV200 (strict creator143), тот же B17 route8, 7649 валидных и 47 invalid zeros. Новый B18 использует только точно принятые B17 обработанные X1s targets, center [200:15800] 15600 samples, frozen official YAMNet 521 public scores; не raw S/N, не embedding или перегенерация. Все 7649 digest joins и 47 zero invalid независимо проверены, 4/4 exact repeats, 0 clips, official model and original cached B14 scores + FIT-only normalization unchanged (521→128 LN/SiLU→6 coarse/23 fine,70 813 parameters, seed45). Score17.594s CPU single-thread, no external waveform transfer. A только исходные scores, B actual predetermined accepted augmented **41 980 из 48 000** positions, 6020 original; A48 000 original. Same architecture, initial state, order, optimizer/budget 2000×24 each, AdamW .001→.0001 WD.0002 clip2.0 leafWeight.25, checkpoint250/500/1000/1500/2000. Actual repeat dry 4/4 bitwise; Windows timer medians rounded0, not zero compute; actual A loop4.89s B5.47s, supervised end-to-end43.265s, CPU only, no restart or failed guard. Final single CAL/DEV evaluation only after both final checkpoint receipts. Actual 4000 optimizer updates. Independent numeric QA matched aggregate/paired CI, exact receipts, no model rerun.

| Strict creator DEV143 | A | B |
|---|---:|---:|
| Accuracy | 50.35% | 58.04% |
| Row macroF1 | .457694 | .532536 |
| Source-equal macroF1 | .438818 | .548329 |
| Balanced accuracy | .448539 | .546857 |
| Top2 | .692308 | .797203 |
| Clean raw false-type | 8/40 | 3/40 |
| noise vs none AUROC | .854854 | .884709 |
| Fine strict56 top1 / top2 | .214286/.482143 | .375/.517857 |

Paired strict source-equal delta +.109511, source CI [.006033,.213124] but primary crossed source×speaker CI [−.040809,.272056], 1459 valid replicates. Raw clean false-type delta−.125. Thus **practical_B_gain_signal=false** (primary CI crosses0). Full viewed DEV200 row F1 .403096→.478093, accuracy43→50%. Original FIT resubstitution row F1 .884320→.711527; FIT-to-strict gap .426626→.178992 — descriptive reduced fit/memorization, no held-out generalization proof. Historic B14 N240 source-equal .512947, B18 B +.035381 crossed CI [−.097685,.199946]; longer repeat A −.074130. Observed B17 B stronger on same reused strict143: source-equal .609044 vs B18 B .548329, row .627872 vs .532536; B18 raw clean lower7.5% vs B17 10%, not paired cross-model confidence comparison. No promotion.

B18 CAL threshold None both arms (B max precision≥.5 coverage .62857 vs required .90, T1.5). All abstain. usable_development_signal=false; production_pass=false. One seed, old viewed DEV, same physical source groups recombined, YAMNet AudioSet pretraining overlap unknown. No independent-confirm/real/OOD/semantic claim. Fine classifiers exploratory only. 

## Reproduction and artifacts
code/ exact prospective native B18 package, reference_b14_native/ exact code/provenance/runtime wheel lock and prior receipts (official binary and private score arrays omitted), reference_b13_r1/ exact B13 evaluation utilities, reference_b17/ exact previously accepted bank aggregate/plan and independent audit. run/ full actual PLAN/SCORE/DRY/recipe/supervisor/aggregate/10 checkpoint receipts. PRIVATE_ROWS omitted only from public, hashes retained. Owner-private ZIP separately includes **all10 exact checkpoints with optimizer/history**, final per-row CAL/dev and score slot diagnostics, original normalization arrays and fixed B17 mask/order/slots; no raw waveform or large score bank arrays. Model binaries and raw data NEVER public. Inference on G5 requires pinned official model and exact FIT-only norm: YAMNet 15600 samples, logits clip epsilon1e-5, historical mean/std floor.25 and zclip6, head_native.model() + checkpoint['model'] strict, raw family logits; no accepted confidence threshold. See code/README_RU.md, separate isolated paths and explicit fresh stage gates. 
