# SCOPE revision: design freeze (written 2026-12-16, before any result of the revised layer was computed)

## Why a revision
The v5 audit found three weaknesses of the SCOPE-v2 configuration:
1. Colour normalisation in Phase 1 lowered AUC on histopathology (Reinhard) and fundus (FOV crop + Shades-of-Gray).
2. Equal averaging of experts let a weak expert (BiomedCLIP on fundus) pull the ensemble below the best single expert.
3. (Not addressed here) balanced accuracy at a fixed threshold depends on the prevalence of the unlabelled batch.

## Revisions (fixed now, not tuned afterwards)
R1. Phase 1 is restricted to artefact removal that uses no colour statistics.
    CT: Otsu body ROI (unchanged). Histopathology: no transform. Dermoscopy: no transform. Fundus: no transform.
    Rationale: foundation encoders were pretrained on colour-varied data; colour transforms alter diagnostic colour.
R2. Training-only expert weighting. For each encoder k, the gated layer is run in leave-one-training-hospital-out
    folds over the training hospitals that hold >= m = 5 cases of at least two test classes. The weight is
    w_k proportional to max(mean inner AUC_k - 0.5, 0.02). Equal weights when no inner fold exists.
    The same gate and per-hospital standardisation are used in the inner folds. No test-hospital information is used.
R3. Gate, regularisation (C = 0.05), balanced cell weights, m = 5 and log-probability averaging are unchanged.

## Evaluation (all reported, whatever the outcome)
- Leave-one-source-out on CT, histopathology, dermoscopy, fundus; factorial ablation input x weighting.
- Paired cluster bootstrap (B = 2000) of the mean site difference against ERM on the same input and experts,
  and against the SCOPE-v2 configuration. Holm within each family.
- Controlled confounding (rho in 0.5, 0.7, 0.9, 0.95, 1; 3 draws; same seeds as before).
- Established baselines recomputed on the revised input.
- Sensitivity to n_t and to batch prevalence.
The four datasets were already used to develop the layer, so these results are not confirmatory and will be
described as such in the manuscript.
