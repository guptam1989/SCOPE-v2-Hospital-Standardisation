# Plan: two control analyses requested by the Q1 audit v10 (written 2026-12-23, before the runs)

Status: exploratory and post hoc. All six collections were analysed before this plan was written, so no result here is
confirmatory, and the manuscript will say so. The variants, the pairs to test, the sanity checks and the rule for the
text are fixed here before any run. Either outcome is reported.

Common to both analyses: the folds, the artefact-only input, the encoders, the regulariser C = 0.05, the cell weights
1/n_{s,y}, the gate threshold m = 5 and the leave-one-source-out restriction of each training set to the classes of the
test hospital are those of code/scope_rev.py. Tests are the paired cluster bootstrap of the mean site AUC difference
(B = 2000, resampling patients for CT, slides for histopathology and images elsewhere, seed 1, the same draws for every
pair of a collection), two-sided, Holm-corrected over the pairs of each analysis within each collection. Balanced
accuracy at the default threshold is reported as a descriptive mean over sites, without tests.

## C1. Training without the single-class sources (code/controls.py c1)
Question: does pooled training (ERM) on the training hospitals that hold two classes reproduce the AUC gain of
SCOPE-v2? The decomposition (PLAN_decomposition_power.md) traced the CT gain to the standardisation of the single-class
training sources, and centring a single-class source removes its disease information together with its offset, which
resembles removing that source.

Definition, per fold: a training hospital is kept if it holds at least m = 5 cases of at least two classes within the
fold's training set (the rule of the gate and of the two-class-hospitals-only variant of the decomposition). The others
are the single-class sources and are dropped.

Collections: only those that have such sources. From the label counts of the saved features, these are CT (Zhao,
Bjorke, Cohen and Jun, COVID-19 only, all training-only) and glaucoma (DR-HAGIS and EyePACS-Glaucoma, glaucoma only,
and JSIEC, normal only, all training-only). Histopathology, dermoscopy, fundus photographs and chest radiographs have no
such source (PadChest holds 10 abnormal and 6 normal images), so C1 equals the main analysis there and is not run.

Variants per fold:
| Variant | Training hospitals | Method | Expert weights |
|---|---|---|---|
| erm_all (= erm_rev) | all | ERM | equal |
| erm_all_w (= erm_rev_w) | all | ERM | training-only (LOHO) |
| scope_all (= scope_rev) | all | SCOPE-v2 | training-only (LOHO) |
| erm_drop | two-class only | ERM | equal |
| erm_drop_w | two-class only | ERM | training-only, recomputed on the reduced set |
| scope_drop | two-class only | SCOPE-v2, gate and weights recomputed on the reduced set | training-only |

Pairs (Holm over these five within each collection):
1. scope_all - erm_drop (primary)
2. scope_all - erm_drop_w
3. erm_drop - erm_all
4. scope_drop - scope_all
5. scope_drop - erm_drop

Sanity check: erm_all, erm_all_w and scope_all must reproduce the site AUCs of results/rev_<kind>.json to within
0.001, otherwise the run stops and nothing is reported.

Rule for the text, fixed now: if pair 1 on CT has a Holm-corrected p >= 0.05, the paper states that the CT gain is
reproduced by excluding the single-class sources from pooled training. If p < 0.05 with a positive difference, it states
that excluding them does not reproduce the gain. The difference and its interval are reported in either case. The same
rule is applied to glaucoma.

## C2. ComBat with the class label as a protected covariate (code/controls.py c2)
Question: does ComBat with the diagnostic class protected in training, which is the standard use of ComBat with
biological covariates (Johnson et al. 2007, Fortin et al. 2018), close the gap to SCOPE-v2? The ComBat baseline of the
paper (code/baselines.py, t_combat) uses no covariate.

Implementation, per encoder, on the embeddings z-scored with the training statistics (parametric ComBat as in
neuroCombat):
- Design X = [one-hot site, one-hot class without the reference class] over the training cases. Coefficients by least
  squares. Grand mean = case-weighted mean of the site coefficients. Pooled variance = mean squared residual of the
  full design. Standardised data s = (z - grand mean - class term) / sqrt(pooled variance).
- Per site, empirical-Bayes location and scale from s, with the normal and inverse-gamma priors across features and the
  30 iterations of t_combat. Adjusted data = (s - gamma*) / sqrt(delta*) * sqrt(pooled variance) + grand mean + class term.
- The unseen hospital: its labels are unknown, so the class covariate is used only where labels exist, namely in the
  training hospitals. The unseen hospital is standardised with the class term set to its mean over the training cases,
  and its location and scale are estimated in the same way from its unlabelled cases. Iterating with predicted labels
  would be a new transductive method and is not done.
- The rank of X is recorded per fold and encoder. With two-class training hospitals present, the class effect is
  identified.
- Same experts, C, cell weights and equal expert weights as the ComBat baseline of Table 5. No gate, as for that baseline.

Variants: combat_nc (the same code without the class term) and combat_cls (with it). Loaded for comparison on the same
rows: scope_rev and erm_rev from results/rev_preds, and the ComBat baseline of Table 5 (combat_ens) from
results/base_preds. Row alignment is asserted on the saved labels.

Collections: all six.

Pairs (Holm over these three within each collection):
1. scope_rev - combat_cls (primary)
2. combat_cls - combat_nc
3. combat_cls - erm_rev

Implementation check (descriptive, no test): site AUCs of combat_nc against combat_ens of Table 5.

Rule for the text, fixed now: class-protected ComBat is reported in the supplement and in one sentence of the
comparison with established baselines. It is not added to Table 5 or to its counts, because it was added after Table 5
had been seen. Every collection in which pair 1 is significant in either direction is named.

## Outputs
results/ctl_c1_<kind>.csv and results/ctl_c2_<kind>.csv (site AUC and balanced accuracy per variant),
results/ctl_c1_<kind>_boot.csv and results/ctl_c2_<kind>_boot.csv, results/ctl_preds/, results/ctl_checks.csv,
tables/numbers_ctl.tex (macros \vc...), tables/sup_ctl_c1.tex and tables/sup_ctl_c2.tex.

## Technical note (2026-12-23, after the first run)
The C1 run for glaucoma (job 53006) stopped before any result was written, because the temporary memory-mapped files
of joblib in /dev/shm of the compute node were no longer found ("A task has failed to un-serialize",
FileNotFoundError). The CT part of C1 and all of C2 completed. C1 for glaucoma is rerun unchanged, with the joblib
temporary folder on /Data4 instead of /dev/shm, followed by the statistics step. No analysis choice is changed.

## Note on table numbering (2026-12-23, after the runs)
The plan calls the table of established baselines "Table 5". In the compiled manuscript it is Table 4 (tab:base), and
Table 5 is the comparison with fine-tuned networks. The analyses refer to the baseline table and are unaffected.
