# Plan: decomposition of the SCOPE gain and power analysis (written 2026-12-22, before the runs)

Status: exploratory. All six collections were already analysed, so no result here is confirmatory, and the
manuscript will say so. The variants and the pairs to test are fixed here before any run.

## E1. Decomposition of the gain (code/decomp.py)
Same folds, input (artefact-only), encoders, regulariser C = 0.05, cell weights 1/n_{s,y} and gate (m = 5) as
scope_rev. The expert weights are the training-only LOHO weights of scope_rev, computed once per fold and shared
by every variant, so that only the standardisation differs. When the gate fails, every variant equals ERM.

| Variant | Training hospitals | Test batch |
|---|---|---|
| erm | none | none |
| full (= scope_rev) | centre + scale, all | centre + scale |
| centre | centre only, all | centre only |
| scale | scale only, all | scale only |
| train_only | centre + scale, all | none |
| test_only | none | centre + scale |
| mixed_only | centre + scale, only hospitals with >= 5 cases of two classes | centre + scale |

Sanity check: full must reproduce scope_rev site AUCs (to within 0.001).
Tests: paired cluster bootstrap (B = 2000) of the mean site AUC difference, per collection, for each variant vs erm
and for full vs each variant. Holm correction within each collection (12 pairs).
Pooled over all sites: Wilcoxon signed-rank of site differences, and the share of the full gain that each single
component recovers ((variant - erm) / (full - erm), on pooled means).
Stratum: test folds with two classes vs three classes (post hoc, descriptive only).

## E2. Power analysis (code/power.py)
Input: per-site AUC gain scope_rev - erm_rev from results/rev_<kind>.json.
1. Observed mean, SD and number of sites per collection and pooled.
2. Sites needed for 80% power (two-sided alpha = 0.05, one-sample t, noncentral t) for effects equal to the pooled
   mean, the pooled median, and the pooled mean without the largest-gain site, using the pooled SD.
3. Resampling power: draw K sites with replacement from the observed gains, Wilcoxon signed-rank p < 0.05,
   2000 draws, K in 5..200.
4. Minimum detectable effect at the present number of sites.

## Amendment 1 (2026-12-22, after the CT and histology AUC results of E1, before any other collection was inspected)
Within one test hospital, AUC does not change when every logit is shifted by the same constant. Centring the test
batch is such a shift for a binary task, so for binary tasks the test-side centring cannot change AUC by construction,
and its expected role is the decision threshold. Balanced accuracy at the default (argmax) threshold is therefore added
as a secondary metric for every variant, and the predictions are saved so that its paired cluster bootstrap (B = 2000,
same pairs, Holm within collection) runs from the saved files. The AUC analysis is unchanged, and the rerun must
reproduce the AUC values already obtained.

## Correction (2026-12-22, noticed while writing up)
E1 lists "12 pairs" for the Holm correction. The design has 11 (six variants against erm and five against full),
and the code corrects over these 11. The count in E1 was an arithmetic slip, and no analysis was changed.
The pooled Wilcoxon test of the site gains in power.py was not listed in E2 and is reported as unplanned.
