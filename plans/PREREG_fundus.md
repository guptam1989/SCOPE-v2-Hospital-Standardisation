# Pre-registration: confirmatory fundus evaluation of SCOPE-v2

Written 2026-12-15, before any fundus image was downloaded, embedded or scored. The method is frozen as described in manuscript/main.tex (SCOPE-v2) and code/carp.py at this date. Nothing below may be changed after the first result is seen. Any deviation will be reported as such in the paper.

## Data
- **Sites (4):**

  | Site | Source | Hugging Face mirror |
  |---|---|---|
  | APTOS | India, Aravind Eye Hospital | bumbledeep/aptos |
  | Messidor-2 | France | sngsfydy/Messidor2 |
  | IDRiD | India, Nanded | amin-nejad/idrid-disease-grading, train + test |
  | EyePACS | USA | bumbledeep/eyepacs |

  All are streamed, never stored.
- **Task:** referable diabetic retinopathy (ICDR grade >= 2) against non-referable (grade 0-1).
- **Sampling:** at most 1,000 images per site, drawn at the site's natural prevalence. Each stream is shuffled (seed 0, buffer 5,000) and read until 1,000 images are collected. Smaller sites are used whole.
- **Unit of analysis:** the image. Patient identifiers are not available in these mirrors, which is a declared limitation.

## Phase 1 (label-free), variant "fov"
1. Field-of-view mask: max RGB channel > 15, largest connected component.
2. Crop to the mask box, pad to square, and set pixels outside the mask to zero.
3. Shades-of-Gray colour constancy (p = 6), with the illuminant estimated inside the mask only.

A "raw" variant is extracted for reference only.

## Phase 2 encoders
MedSigLIP-448 and BiomedCLIP. This is the same set as for CT and dermoscopy, fixed by the rule "general medical encoders for modalities without a pathology-scale domain encoder".

## Phases 3-4
`srcnorm_ens` with gate m = 5, C = 0.05 and site x class balanced weights, identical to the other modalities.

## Primary endpoint
Mean leave-one-site-out AUC of SCOPE-v2 minus ERM on the same experts (`erm_ens`). Paired bootstrap, B = 5000, resampling images, with all sites resampled per draw. Two-sided.

**Hypothesis H1:** the difference is > 0.

## Secondary endpoints
- Per-site differences (Holm-corrected).
- Balanced accuracy at the default threshold.
- Controlled confounding at rho in {0.5, 0.7, 0.9, 0.95, 1}, 3 draws, all ordered site triples with >= 15 cases per class:
  - AUC at rho = 1 for SCOPE-v2 against ungated standardisation;
  - AUC at rho = 0.95 for SCOPE-v2 against ERM.

## Reporting
All endpoints are reported whatever their direction, in the main text.
