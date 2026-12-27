# B4 prospective G5 C1 guard revision (NOT executed on C1)
Original public exp11c smoke package unchanged. This separate prospective version adds actual raw_sha+denoised_sha for clean inputs, strict all-method scene/source/speaker/raw/D/q/event paired joins, replays aggregate from actual CSV, known external C1 SHA in combine. Fixed lambda bound ±.5 implies unequal absolute correction energy for X/P; feasibility only, not matched-energy superiority. No model results from this revision.

Run exact stock C1 only, pinned fe16c5b, synthetic full24 and corrected B1 TRAIN cache on G5:
    python -X utf8 -B b4_evidence.py --repo <pinned> --model <C1_600.pt> --model-sha <KNOWN_C1_SHA> --model-label C1_600 --device cuda --mode synthetic --profile full24 --out <fresh_syn>
    python -X utf8 -B b4_evidence.py --repo <pinned> --model <C1_600.pt> --model-sha <KNOWN_C1_SHA> --model-label C1_600 --device cuda --mode real_cache --profile full24 --cache <corrected_B1_prepare_v2> --out <fresh_real>
    python -X utf8 -B combine_b4.py --synthetic <syn> --real <real> --c1-sha <KNOWN_C1_SHA> --out <fresh_decision.json>

No optimizer, no model weights exported, no E6. Private rows remain G5. Gates unchanged, see original B4 README/actual negative distinct result. B5 separate review only, not authorized. Prospectively exact all-method hash identity and aggregate replay required. Tests portable --repo <pinned> (or SMD_REPO); five + two mock tests pass, actual single synthetic D clean SHA test pass. No C1 actual execution here.
