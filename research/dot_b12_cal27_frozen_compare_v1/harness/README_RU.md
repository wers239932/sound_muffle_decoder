# B12 G5 guarded CAL27 harness — prospective, no model execution here

Separate prospective hardening after actual B12 DSP-only CAL12 result (unchanged report and original b12_screen.py/PREREG). G5 online verification handled separately by coordinator; this archive does NOT run or authorize optimizer. No new audio acquisition, no official train/confirm WAV access, no source re-selection. Code-only package, **private CAL transfer separate**, do not publish audio/role IDs. Full one-per-27 CAL speaker selection exact SHA7b2fb93887c6d7a89bd41ee4c8988743490f6698c794494d6a8085eb59b6d517. User project-only. 

## Exact PRIVATE data staging

Use Sound_Only_B12_CAL27_PRIVATE_TRANSFER.zip, 4,093,934 B, SHA b4b045214fc1be30301e31ea71b56544e547a4e2fd01003f9fa51e0f5a0deb76, private manifest SHA3581136c9aac7253333bf1f29710d83caa1f3b6a1959fb3d496fe3f16c5b39d2. Contains only the already-acquired selected27 adult CAL WAV bodies (5,348,100 raw bytes), exact frozen selection, minimal role/PCM receipt mapping, README. No unselected WAV, official train/confirm body, no mixed-role archive. Every original raw SHA, Git blob identity, decoded PCM SHA/sample count and source receipt checked from local exact bytes, no new download. No activity re-selection, no substitute clip. Private Library ID supplied by coordinator; verify transferred bytes not just filename. Attribution SpeechOcean762/OpenSLR101, CC BY 4.0, source commit613968e3b0b789fc33936fb5eba1973176ba7d11. Do not publish this private archive.

Fresh isolated extraction with safe staged helper, no extra paths or files:

    python -X utf8 -B stage_cal27.py stage --zip <PRIVATE_CAL27_ZIP> --dest <fresh_CALonly_root>

Helper binds outer ZIP SHA/size, manifest/selection SHA, exact 30 archive entry inventory, no unsafe paths/symlinks, all27 raw/Git/PCM sample/hash, and atomic fresh-directory rename. If transfer/CRC/extraction blocked stop; preserve partial dir, don't materialize full mixed-role archives or silently retry uncertain transfer. Verify stage again read-only if needed:

    python -X utf8 -B stage_cal27.py verify --cal-root <fresh_CALonly_root>

## Exact frozen models on G5 (only after B4 and resource approval)

Both actual models use exactly same frozen selection and original B12 prereg. Pinned repo fe16c5b1f9b0c1a5b098466f8ed67589d83eb615, exact 110 src Python hashes required. Original b12_screen.py and PREREG unchanged. C1 known **historic prior receipt SHA**703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 and exact frozen model state SHA eabcc9ca68eff518260a4849d7ca033f35ac8cf50f1919427713c0d725fcf28f (prior B0/B2/B2c verified, current B4 same). Require both known literal and caller externally supplied SHA equality; do not substitute an arbitrary file/hash. Public original exp11c exact SHA621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56 separate reference. Same CUDA runtime, no optimizer. Native first2s D model input / last1s target, actual G5 full CAL27 fixed one clip/speaker. Maximum600 seconds/model hard subprocess bound, fresh output outside CAL data root. Activity and q exclusions exactly unchanged, no alternative clips, no change outcomes. 

    python -X utf8 -B g5_run_guarded.py --repo <pinned_repo> --cal-root <fresh_CALonly_root> --model-label C1_600 --checkpoint <stock_C1_600.pt> --model-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --trusted-c1-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --out <fresh_C1>
    python -X utf8 -B g5_run_guarded.py --repo <pinned_repo> --cal-root <fresh_CALonly_root> --model-label public_exp11c --checkpoint <repo/results/checkpoints/exp11c_real_nonvoice_specsub_soft.pt> --model-sha 621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56 --trusted-c1-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --out <fresh_exp11c>

If incomplete, missing true COMPLETE, model state/provenance mismatch, or any guard failure, stop, keep receipts, do NOT compare or substitute/overwrite. Child exit alone isn't success. Wrapper verifies original COMPLETE, exact run/data/config identities, all expected source/method/case and unique negative rows, then validates aggregate and saves GUARDED_COMPLETE. 

## Guarded paired model comparison

    python -X utf8 -B compare_models_guarded.py --exp11c <fresh_exp11c> --c1 <fresh_C1> --selection <fresh_CALonly_root/FROZEN_CAL_SELECTION_PRIVATE.json> --trusted-c1-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --out <fresh_guarded_comparison.json>

Guard independently revalidates both exact guarded receipts and original complete/plan/aggregate/rows SHA, known C1 checksum and state, public exp11c SHA, same Torch/CUDA and exact tool hashes. Before any aggregate recompute it checks exact 27 source receipts, original selection CAL/adult/crop/PCM hashes, fixed activity/analogue exclusion, 4 unique expected case slots per eligible source (q failures allowed but excluded as prereg), exact per-method/domain/case row sets with raw/D/negative/prompt/metric identities, exact unique negatives per method/carrier/speaker, no duplicate dictionary collapse, exact output reuse across negative template trials. Every D baseline row and clean negative D identical across models, no real source re-ranking, source receipt maps equal; recompute original aggregate only after guards. Compare actual same bytes and group speaker/event bootstrap. If 0 or few eligible cases, report denominator; never call a small CAL developmental template screen FP/min or real confirmation. No production pass.

## Tests/status
24/24 synthetic metadata/row/identity unit tests pass, no actual model or audio processed by tests; duplicate/missing/extra pair/clean/case, wrong source role/flags/hash/negative output/metric signs, known C1 SHA/state and external expected SHA checks. Original actual B12 DSP preflight remains complete on 5/12 eligible speakers, 7 activity exclusions no replacements, 20 matched cases×2 domains, 5 unique speech target seconds. No neural result yet. New wrapper, staging and compare code are prospective; G5 model execution and real full CAL27 activity exclusions not known. Original actual report hashes unchanged; no thresholds changed.

Code-only archive contains no WAV, private selected roster or individual source/prompt/hash mapping. Raw audio and selected role mappings stay in separate PRIVATE transfer. No optimizer/E6/new download/real operational FP/min or user data publication.
