# B2b — raw → specsub_soft → frozen decoder observability, 2026-12-26

**DIAGNOSTIC_COMPLETE; rejected B1 remains NO-GO, no training/promotion.**

G5 frozen CUDA run 20:12:21.219–20:12:46.876 UTC, elapsed 25.614s. Separate pinned LF detached fe16c5b (110/110 SHA; exact B2b source hashes and v3 helpers verified). 12 synthetic pairs across 4 mathematical clusters with actual stock specsub_soft before the real-panel run (4.502s); raw differential max error 1.37e−8, oracle 2.55e−9; collision bound, changed input hash rejection, historical rejected-status contract PASS. Exact historical v3 status SHA 3ee1b6f419538950fe03fb26990207e9fb278504b3a73510793b753a4d923c22 unchanged; no READY/manifest in historical rejected run. Replayed 23 physical FS×3 α=69 pairs, 49 candidate groups, 45 aperture rejections, 68 parity checks, maxrel 9.33954e−8, maxabs 2.38419e−7 (identical historical aggregates). Historical data preserved only counts, so no preexisting independent per-pair hash proof. B2b replay creates digest of exact ordered in-memory pair inputs; verifies before/after each model. No per-pair rows or audio written by B2b. No E6/train waveform.

Pooled equal physical-source means across 23 clusters, 69 pairs:

| stage | gdiff mean | gdiff median | SDR_add mean dB | abs null p95 | outside-W energy / e² (same 1s) |
|---|---:|---:|---:|---:|---:|
| raw | ~1 | ~1 | 118.0276 | 3.98e−8 | 0 |
| D | 0.72830 | 0.82654 | 12.87783 | 0.16384 | 0.003893 |
| C0 | 0.30534 | 0.23714 | 3.46592 | 0.01238 | 0.260074 |
| C1 | 0.27886 | 0.15502 | 3.21612 | 0.00955 | 0.103675 |
| C3 | 0.32871 | 0.27284 | 3.72377 | 0.01739 | 0.130596 |

D gdiff by α=1/.5/.25: .8078/.7276/.6495; C0 .3582/.3205/.2372; C1 .3254/.2902/.2210; C3 .3757/.3402/.2702. All models attenuate event differential relative to D, though residual-source suppression reduces null projection. Paired source-cluster bootstraps 4000 reps, seed194574:

| model minus D | gdiff mean delta [95% CI] | SDR_add dB delta [95% CI] |
|---|---|---|
| C0 | -0.42296 [-0.53708,-0.30945] | -9.41191 [-12.14472,-6.76481] |
| C1 | -0.44944 [-0.56393,-0.33225] | -9.66170 [-12.32361,-7.15168] |
| C3 | -0.39959 [-0.51831,-0.28200] | -9.15406 [-11.91905,-6.58698] |

0/69 exact byte collisions in target, target+guard or actual C0/C1/C3 crop. No information-theoretic impossibility conclusion. In these accepted-aperture but rejected-panel development examples, D preserves appreciable event differential; decoders substantially attenuate it and may spread energy. Raw and D are mixtures with speech, not valid full-source separated outputs; D absolute null includes residual speech/bed and is not a decoder hallucination metric. Addition SDR is a paired differential measurement, not complete separation quality. C1−C0 SDR−0.24979 CI[-1.01666,+0.43778], C3−C0 +0.25786 CI[-0.42800,+0.91130]: no superiority supported. Panel fails independent B1 source minimum 24; results diagnostic only, no threshold or model selection, no continuous FP/min.

### Reproduce
Use exact pinned LF source described in B2a (read-only after checkout), canonical val and train metadata, original unchanged rejected status and frozen checkpoint fingerprints. No private source path or audio/weights distributed.
    python -X utf8 -B code/test_b2b.py --repo <pinned-repo> --out <fresh-private-test>
    python -X utf8 -B code/b2_observability.py --repo <pinned-repo> --val <canonical-data> --train-meta <canonical-train-json> --b1-status <historical-rejected-status-json> --status-sha 3ee1b6f419538950fe03fb26990207e9fb278504b3a73510793b753a4d923c22 --c0 <C0_600.pt> --c0-sha 926c1eb01b04ab7e3a13f3ffd7905c6b1081ec0ae570524c141b4622ea316bb7 --c1 <C1_600.pt> --c1-sha 703cc99cf57f0384942a3b9ed7113a9872d64226137e199d2adf57ff39cf2082 --c3 <C3_600.pt> --c3-sha fa9b24e8dc44e2946c0396f4fb7c3978b984e75bdc10f3039414ebfa389e1371 --device cuda --batch 4 --out <fresh-private-b2b>
Use idle GPU, separate from B2a. DIAGNOSTIC_COMPLETE summary and all four aggregate SHA verified on G5. Exact input package SHA 26d56cf233ab77bdcc247090823915c4af70029988c254c2d5cce00ba8b06daf. This does not generate B1 READY or represent a model training run.
