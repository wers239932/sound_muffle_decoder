# B19 native handoff (code only initially)

All stages require root explicit authorization; no actual canonical waveform/D(S)/GPU/optimizer was accessed by author. Use existing G5 dot_research/.venv/Scripts/python.exe -X utf8 -B, from this directory. Exact model/source/checkpoint paths derive from known G5 isolated root, no external downloads or original edits. Set CUDA_VISIBLE_DEVICES=-1, OMP/MKL/OPENBLAS/NUMEXPR threads1 for plan/prep if desired; for actual CUDA dry/train/eval use separate process with visible GPU and CUBLAS_WORKSPACE_CONFIG=:4096:8 BEFORE Python. No simultaneous heavy compute.

STAGE1 (immediate after review):
1. b19_train.py plan --out <B19/run1> : metadata only, exact plan and 1200x8 order/anchors. PLAN_READY.
2. b19_train.py prep --out <same> : root-approved TRAIN-only exact D(S) E bank with replay, hard600s. PREP_READY or NO_GO; no val waveform. 
3. b19_train.py dry-obs --out <same> --approved-prep-sha <actual PREP_READY SHA> : deterministic actual CUDA no optimizer; DRY_READY.
4. b19_train.py train-obs --out <same> --approved-prep-sha <same> --approved-dry-sha <actual OBS_DRY_READY SHA> : one fresh1200 run, atomic marks, no resume/failure retry; hard30min. OBS_MODELS/TRAIN_COMPLETE.
5. b19_eval.py obs --out <same> --approved-obs-sha <final step001200.pt SHA> : actual old heldout exact D+/D(S) minus paired stage1, frozen C1/exp11c. OBS_EVAL and OBS_GATE. STOP if NO_GO_OBSERVATION. R is observed processing difference, never original N.

STAGE2 ONLY AFTER OBS_GATE GO and explicit approval:
6. b19_train.py dry-fusion --out <same> --approved-gate-sha <actual OBS_GATE SHA> : stock widened init parity and deterministic stock physical loss A/B. No optimizer. 
7. b19_train.py train-fusion --out <same> --approved-gate-sha <same> --approved-dry-sha <FUSION_DRY_READY SHA> --arm A then B, fresh1200 each, no resume/retry, hard30min each.
8. b19_eval.py fusion --out <same> --approved-gate-sha <same>, both final checkpoints required. Viewed development only. 
9. Independent evaluator supplies authorized prepared processed-X native2s [N,32000] float32 with known hash and qualified source manifest external. b19_eval.py panel-predict --out <same> --kind C1|exp11c|R|A|B --input <private X.npy> --approved-input-sha <SHA> --approved-gate-sha <GO SHA for A/B> --name <fresh isolated name> . Outputs pred target1s and exact receipt. No labels/raw N/S input or new training. R observer diagnostic only. Independent evaluation/semantic qualification separate, no demo-based selection or deployment.

Preserve all local private receipts and checkpoint files. Public aggregate only after independent audit, no private rows/IDs/audio. All failure markers are final no-go for this version; no auto retries or narrower threshold.