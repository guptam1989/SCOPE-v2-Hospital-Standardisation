"""Matched held-out comparison against SCOPE: patient AUC with 95% bootstrap CI, balanced accuracy at 0.5,
expected calibration error, and paired DeLong p-value of every model vs the reference SCOPE model.
Fine-tuned CNN predictions are averaged over seeds.
usage: stats_scope.py <results_dir> [reference_model]"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

R = sys.argv[1]


def delong(y, p1, p2):
    pos, neg = p1[y == 1], p1[y == 0]; pos2, neg2 = p2[y == 1], p2[y == 0]
    def v(a, b):
        psi = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
        return psi.mean(1), psi.mean(0), psi.mean()
    v10a, v01a, A = v(pos, neg); v10b, v01b, B = v(pos2, neg2)
    s10, s01 = np.cov(np.vstack([v10a, v10b])), np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(pos) + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(neg)
    return 2 * stats.norm.sf(abs((A - B) / np.sqrt(var))) if var > 0 else 1.0


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    return float(sum(abs(y[k == b].mean() - p[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any()))


rows = []
for site in ["Morozov", "Rahimzadeh", "SPGC"]:
    preds = {}
    for f in glob.glob(f"{R}/preds/*_loso_{site}_*.csv"):
        model = os.path.basename(f)[:-4].split("_loso_")[0]
        preds.setdefault(model, []).append(pd.read_csv(f, index_col=0))
    ref_name = sys.argv[2] if len(sys.argv) > 2 else ("scope_roi" if "scope_roi" in preds else "scope_raw")
    if ref_name not in preds:
        continue
    ref = pd.concat(preds[ref_name]).groupby(level=0).mean()
    for model, L in sorted(preds.items()):
        P = pd.concat(L).groupby(level=0).mean()
        common = ref.index.intersection(P.index)
        P, r = P.loc[common], ref.loc[common]
        y, p = P.y.values.astype(int), P.p.values
        lo, hi = boot_ci(y, p)
        rows.append(dict(site=site, model=model, n=len(y), auc=roc_auc_score(y, p), ci_lo=lo, ci_hi=hi,
                         bacc=balanced_accuracy_score(y, p > 0.5), ece=ece(y, p),
                         p_vs_ref=np.nan if model == ref_name else delong(y, r.p.values, p), ref=ref_name, seeds=len(L)))
T = pd.DataFrame(rows)
T.to_csv(f"{R}/stats_scope.csv", index=False)
print(T.round(4).to_string(index=False))
