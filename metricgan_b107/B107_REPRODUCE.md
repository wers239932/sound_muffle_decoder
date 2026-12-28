# B107 source-only reproducibility and private dependency overlay

The public files preserve the **exact reviewed source of the completed historical v3 run**. They intentionally do not contain trained B94/V1 states, official model binaries, recordings, private source/group manifests, local paths or private locks/receipts. The historical runner requires these original, separately authorized local artifacts and their immutable hashes. A third party cannot reproduce the historical bytes or run this archival entry point without those artifacts. Do not invent replacements for a historical lock, bypass a guard or claim that a new cohort is B107.

For new authorized data, independently train/reproduce B94 using the existing `metricgan_b94/B94_RECIPE.md` and `metricgan_router` source. Freeze your own disjoint FIT/CAL and previously unused physical TEST, predefine interval/group roles and lengths, render stock MetricGAN using the official pinned checkpoint on full original context, then pass only Y to the fixed estimators as described in B107_PRE.md. Use reference X only in metrics and all prescribed controls. No true level or mask goes into the estimator. The `metrics.py` scorer is exact; its descriptive five-team bootstrap is specific to that cohort size, not a general-purpose independent-observation interval. A modified cohort, launcher, dependency set or estimator needs its own documented lock/protocol and new identity.

## Archival execution environment

CPython 3.11.9, torch==2.7.0 and torchaudio==2.7.0 (CPU), speechbrain==1.0.3, numpy==2.2.6, scipy==1.15.3, soundfile==0.13.1. Native front and B94 iteration are the already published historical modules in the parent source tree. Use official local checkpoint/hyperparams identified by the SHA256 constants in `run_b107.py`; checkpoint is never bundled. The existing `metricgan_router/requirements_metricgan.txt` documents additional native dependencies.

The actual v3 isolated interpreter required an overlay of exactly three **already installed** distributions:

| Distribution | Pinned version | Allowed code |
|---|---|---|
| typing-extensions | 4.13.2 | `typing_extensions.py` |
| packaging | 25.0 | Package sources, licenses submodule, and `py.typed` listed exactly in `dependency_overlay.PACKAGE_FILES` |
| colorama | 0.4.6 | Six package source files listed exactly in the verifier, no tests |

These were not fetched or installed by B107. They were copied as regular files from the authorized existing Python package location. Also copied: each distribution's METADATA, WHEEL and LICENSE files (exact relative whitelist is in `dependency_overlay.py`). No RECORD itself, Python bytecode, tests, other user files, or arbitrary user-site path is added to the isolated interpreter. The result is 35 files totaling 475,460 bytes. Each selected source was verified against its installed dist-info/RECORD SHA256 (URL-safe base64 encoding, no padding) and size before copying. LICENSE and metadata are included only in the *local private overlay*; no third-party code or license files are bundled by this branch.

### Reconstruct the local overlay, if you already have the exact distributions

Use an explicitly authorized local package directory that contains those exact distributions and an empty private directory outside your public checkout/commit. With Python standard library `importlib.metadata.distributions(path=[str(local_package_directory)])` identify only the three names/versions above; inspect their dist-info RECORD as CSV. For each relative pathname in `PACKAGE_FILES`, check that the resolved regular source and all path components stay below that local package directory and are not symlinks/reparse points. Compare the source size and SHA256 base64 digest to its RECORD entry, fail closed on any absent/mismatching entry, and copy only those exact bytes into the dedicated private `dependency_overlay_v3` subdirectory. No installing, network access, or broad path expansion is part of this procedure.

Construct the manifest as JSON object:
- `schema: 1`, `allowed_top_level: ["typing_extensions", "packaging", "colorama"]`
- `versions: {"typing-extensions": "4.13.2", "packaging": "25.0", "colorama": "0.4.6"}`, `record_verified: true`
- `files`: keys are exactly the allowed relative forward-slash file paths (no absolute paths). Every entry is `{"sha256": "<hex bytes digest>", "size": <integer bytes>, "distribution": "<distribution name>"}`.
Serialize with Python `json.dump(..., indent=2, sort_keys=True, allow_nan=False)` and a final LF; UTF-8 without BOM. The exact historical manifest digest was `362c04ad19611927e885a984e13052b0b3322d69ed8dfedc2b7615b6851953eb`. If the reconstructed digest differs, do not claim the original overlay. The exact verifier rejects extra or absent files/directories, symlinks, reparse paths, wrong size/digest, version metadata and unexpected top-level resolution. It verifies overlay before adding that one path to the isolated child.

Archival runner: on Windows, the reviewed supervisor is launched with `python -E -s -B` and the worker subprocess with `-I -B`. The child verifies source and exact owner-held lock before using any historical recording; the independent supervisor checks a 900s monotonic deadline, ≥4 GiB available RAM, and that no competing Python/FFmpeg process is present, with own-child-only termination. Use only the local lock, authorization switch and new exclusive output defined by the archived source. The private historical lock/stop evidence is intentionally not included. Do not remove these protections to make an archive run on your own data. Any new experiment must freeze its own manifest, locks, sources, complete references and controls, and report its own results.

## What is available publicly

`B107_AGGREGATES.json` is the exact completed numeric aggregate; `B107_TECHNICAL_AGGREGATES.json` contains sanitized status/reproduction controls and hashes, not original private receipts. `snapshot_sha256.json` verifies exact public file bytes. No model, source/output WAV, individual meeting IDs, participant IDs, case fingerprints, transcripts, credentials or data/lock payloads appear in the public snapshot. `B107_REPORT_RU.md` sets out the results and the limits of this retrospective diagnostic.
