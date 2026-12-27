# B13 G5 classifier runner — prospective, v1b exact metadata preflight
This contains no WAV, raw N, private labels/source identities, pretrained audio models or decoder weights. No actual optimizer in Dot; 8/8 synthetic feature/split/calibration/paired null tests and 4/4 speaker schema tests PASS; no Torch currently in Dot, actual G5 deterministic repeat-gradient dry mandatory. Original v1 canonical hash literal STOP and v1a speaker schema STOP preserved; v1b exact known prefix identity correction only, no split/minima/order adaptation. The metadata archive v1b already includes exact official metadata; do not copy other-role audio or E6.

From THIS harness directory, reference the actual fresh successful v1b metadata preflight output, not previous failed v1/v1a. Required PRE_READY, SPLIT_PRIVATE, ORDER, METADATA_SUMMARY and PLAN_PRE all exact. If no PRE_READY, STOP before features/model. This runner checks exact preflight SHA + revision/pinned repo and schedule replay. 
   
## Run (one seed, three matched arms, X first)

    python -X utf8 -B b13_run.py features --out <B13_v1b_run> --modality X --max-seconds 450
    python -X utf8 -B b13_run.py dry --out <B13_v1b_run> --arm X
    python -X utf8 -B b13_run.py train-arm --out <B13_v1b_run> --arm X --stop 240 --max-seconds 300

Only if X actual dry passes, train fixed240, checkpoints60/120/180/240. X features only data array channel0, no raw N/S reads. X-only can deliver exploratory result if Y unavailable, but do not inspect dev outcomes then decide whether to alter other arms. If actual C1 available and resource still approved:
   
    python -X utf8 -B b13_run.py features --out <same_B13_v1b_run> --modality Y --checkpoint <trusted_stock_C1_600.pt> --trusted-c1-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --max-seconds 900
    python -X utf8 -B b13_run.py dry --out <same_B13_v1b_run> --arm Y
    python -X utf8 -B b13_run.py train-arm --out <same_B13_v1b_run> --arm Y --stop 240 --max-seconds 300
    python -X utf8 -B b13_run.py dry --out <same_B13_v1b_run> --arm F
    python -X utf8 -B b13_run.py train-arm --out <same_B13_v1b_run> --arm F --stop 240 --max-seconds 300

Frozen C1 exact bytes and full state, identical X/Y input row hashes verified. Same initial state, model capacity, actual Torch/GPU, exact 240×24 row order, optimizer/schedule. CUDA strict deterministic, no threshold bypass. Dry repeats same backward twice bitwise, unchanged initial parameters, no optimizer, per-arm estimated <=280s. A failed step/timeout = stop and preserve committed receipts; no continuation past fixed 240, no seed rerun. Stage time bounds ~45min excluding transfer/metadata; actual step speed measured. If X completes and later arm unavailable, evaluate only completed arms, label exploratory single/partial, no claiming matched effect.
   
After all intended arms finish or explicit numerical/resource STOP:
   
    python -X utf8 -B b13_run.py evaluate --out <same_B13_v1b_run> --arms X,Y,F --name eval_final --max-seconds 450

If only X completed, use --arms X and no paired claims. Final-only viewed dev, strict creator-disjoint subset separately; CAL temperature/abstain fit only from metadata-frozen CAL including row and source-equal 90% precision/50% coverage minima. Unknown threshold may fail; do not fabricate confidence. Fine only from support-eligible actual category labels, no calibrated fine confidence. Source/creator/speaker-equal metrics and paired cluster intervals; no "almost always" release claim, no OOD or independent annotation validation. No detector FP/min. 
   
## Preservation

Private output: PRE_READY, PLAN_PRE, SPLIT_PRIVATE, ORDER.npy, METADATA_SUMMARY, FEATURE_INDEX_PRIVATE, X/Y FEATURE_READY receipts, all DRY receipts, TRAIN_PLAN, models/*/step-*.pt + receipt SHA, eval_final/PRIVATE_ROWS and AGGREGATE/COMPLETE. Feature npy stays G5 private; compact user archive can contain exact weights/checkpoint states/history/plans/receipts/metrics and code, NOT raw cache/feature arrays unless explicitly asked. Public aggregate sanitized (no source/speaker/creator row mapping, logits, private cache paths). 
   
Demo and restoration later separate, no class-conditioned sound generation. Use exact frozen model predictions and authorized original nonmusic environmental reference, blind listening with true labels revealed after guess, no confident invented labels. B13 classifier cannot improve waveform automatically. See PREREG. No E6.
