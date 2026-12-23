# Analysis plan: theory-derived predictor of benefit (fixed 2026-12-22, before any run)

## Question
Does the loss of pooled training predicted by the additive model (Methods, Eq. erm_dir), computed from the training data of each fold only, predict the observed AUC gain of SCOPE-v2 over ERM at the held-out hospital?

## Folds
All 39 leave-one-source-out folds of the final layer, as stored in results/rev_<kind>.json for ct, camelyon, isic, fundus, smdg and cxr. The observed gain is auc(scope_rev) minus auc(erm_rev), already computed. No result of the held-out hospital is used by the predictor.

## Predictor (training data of the fold only)
For each encoder of the final layer:
1. Use the training cases of the positive and negative classes of the configuration only. For CT, CAP cases are excluded from the predictor. The CC-CCII gain is the macro AUC of the paper.
2. z-score the features with the training mean and SD, then project them on the first 64 principal components of the training cases.
3. Estimate the disease contrast Delta as the mean of the within-hospital class-mean differences over training hospitals with at least 5 cases of each class.
4. Estimate Sigma with Ledoit-Wolf shrinkage on the residuals after removing each hospital-class mean.
5. Compute the hospital offsets a_s = mu_s - pi_s * Delta, where mu_s is the hospital mean and pi_s its share of positives. S_a is the covariance of a_s over training hospitals, with equal weights.
6. ERM contrast with cell weights: c_E = Delta + mean(a_s over hospitals with positives) - mean(a_s over hospitals with negatives).
   - w_E = (Sigma + S_a)^-1 c_E.
   - Predicted loss L = Phi(delta / sqrt 2) - Phi(w_E'Delta / sqrt(2 w_E' Sigma w_E)), with delta^2 = Delta' Sigma^-1 Delta.

The predictor of a fold is the mean of L over the encoders of the final layer.

## Endpoints
- **Primary:** Spearman correlation between the predicted loss and the observed gain over the 39 folds. One-sided hypothesis: the correlation is positive, alpha = 0.05. The p-value comes from 10,000 permutations.
- **Secondary:**
  1. The same correlation after centring both variables within each collection.
  2. The correlation without CC-CCII, a three-class task.
  3. The correlation over the 20 folds of the two pre-registered collections.

## Reporting
The results are reported whatever they show. If the primary endpoint is not met, the analysis is reported in the supplement and the main text states this in one sentence.
