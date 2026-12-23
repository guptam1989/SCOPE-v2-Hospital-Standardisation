# Pre-registration: confirmatory glaucoma evaluation of the revised SCOPE layer

Written 2026-12-16, before any SMDG image or metadata file was downloaded, embedded or scored. The layer is frozen as described in DESIGN_scope_revision.md and code/scope_rev.py at this date. Nothing below may be changed after the first result is seen. Any deviation will be reported as such in the paper.

## Data
- **Collection:** SMDG-19 (Kiefer et al., Kaggle `deathtrooper/multichannel-glaucoma-benchmark-dataset`), full-fundus images only. The archive is downloaded to job-local temporary storage, embedded, and deleted.
- **Sites:** the source dataset of each image, taken from the image name with numeric tokens and split tokens (train, test, val, validation) removed.
- **Labels:** metadata label 1 = glaucoma, 0 = non-glaucoma. Glaucoma suspects (-1) and unlabelled images are excluded.
- **Eligible test sites:** every source with at least 30 glaucoma and 30 non-glaucoma images. Sources below this count are used for training only, if they contain at least one labelled image.
- **Sampling:** at most 600 images per source, drawn at the source's natural prevalence after shuffling with seed 0.
- **Unit of analysis:** the image. Patient identifiers are not consistently available, which is a declared limitation.

## Layer
Revised SCOPE layer as follows.
- **Phase 1:** no colour transform. Images are reduced to at most 1024 px, then resized to 448 px.
- **Phase 2:** MedSigLIP-448 and BiomedCLIP.
- **Phases 3-4:** gate m = 5, C = 0.05, cell-balanced weights, and training-only leave-one-hospital-out expert weights with floor 0.02 (`scope_rev`).

## Primary endpoint
Mean leave-one-site-out AUC over the eligible test sites of `scope_rev` minus ERM on the same experts with equal weights (`erm_rev`). Paired bootstrap, B = 2000, resampling images within every site per draw. Two-sided.

**Hypothesis H1:** the difference is > 0.

## Secondary endpoints
- Per-site differences (Holm-corrected).
- `scope_rev` minus `erm_rev_w`, which isolates per-hospital standardisation.
- Balanced accuracy at the default threshold for `scope_rev` against `erm_rev`.
- Controlled confounding, 3 draws, all ordered triples of eligible sites with at least 15 images per class:
  - AUC at rho = 1 for `scope_rev` against ungated standardisation;
  - AUC and balanced accuracy at rho = 0.95 for `scope_rev` against `erm_rev`.
- Established baselines (`baselines.py`) on the same features, reported in full.

## Reporting
All endpoints are reported whatever their direction, in the main text.
