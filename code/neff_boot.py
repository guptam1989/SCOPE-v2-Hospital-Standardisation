"""Uncertainty of the real-data effective-sample-size test (audit v9, option C).
Bootstrap over hospital triples within each collection (B = 2000) of the difference in mean absolute error between
the naive prediction (rho = 0.5 at the same cap) and the n_eff prediction, for the cells used in results/neff_pred.csv.
Also a two-sided sign test over the cells. Writes tables/numbers_nb.tex (\\vb...)."""
import numpy as np, pandas as pd
from scipy.stats import binomtest

B = 2000
rng = np.random.default_rng(3)
Q = pd.read_csv("results/neff_pred.csv")
NAME = {"ct": "Ct", "camelyon": "Cam", "isic": "Isic", "fundus": "Fund", "smdg": "Smdg", "cxr": "Cxr"}
tabs = {}
for k in NAME:
    d = pd.read_csv(f"results/neff_{k}.csv"); d = d[d.method == "scope_rev"]
    d["trip"] = d.A.astype(str) + "|" + d.B.astype(str) + "|" + d.C.astype(str)
    g = d.groupby(["trip", "rho", "cap"])[["auc", "neff"]].mean().unstack(["rho", "cap"])
    tabs[k] = g


def errors(k, idx):
    g = tabs[k].iloc[idx]
    auc, ne = g["auc"].mean(), g["neff"].mean()
    ref = sorted([(ne[(0.5, c)], auc[(0.5, c)]) for c in auc[0.5].index])
    lx, ly = np.log([r[0] for r in ref]), [r[1] for r in ref]
    q = Q[Q.data == k]
    e1 = [abs(auc[(r, c)] - np.interp(np.log(ne[(r, c)]), lx, ly)) for r, c in zip(q.rho, q.cap)]
    e2 = [abs(auc[(r, c)] - auc[(0.5, c)]) for r, c in zip(q.rho, q.cap)]
    return np.array(e1), np.array(e2)


obs = {k: errors(k, np.arange(len(tabs[k]))) for k in NAME}
M = {}
allb = []
for k in NAME:
    n = len(tabs[k]); bs = []
    for _ in range(B):
        e1, e2 = errors(k, rng.integers(0, n, n)); bs.append((e2.sum() - e1.sum(), len(e1)))
    tabs[k + "_bs"] = bs
    diff = np.array([b[0] / b[1] for b in bs]); o = (obs[k][1] - obs[k][0]).mean()
    M[f"vb{NAME[k]}Diff"] = f"${o:+.3f}$"; M[f"vb{NAME[k]}Lo"] = f"${np.percentile(diff, 2.5):+.3f}$"; M[f"vb{NAME[k]}Hi"] = f"${np.percentile(diff, 97.5):+.3f}$"
pool = np.array([sum(tabs[k + "_bs"][b][0] for k in NAME) / sum(tabs[k + "_bs"][b][1] for k in NAME) for b in range(B)])
o_all = np.concatenate([obs[k][1] - obs[k][0] for k in NAME])
M["vbAllDiff"] = f"${o_all.mean():+.3f}$"; M["vbAllLo"] = f"${np.percentile(pool, 2.5):+.3f}$"; M["vbAllHi"] = f"${np.percentile(pool, 97.5):+.3f}$"
p = 2 * min((pool <= 0).mean(), (pool >= 0).mean()); M["vbAllP"] = "<0.001" if p < 0.001 else f"={max(p, 1 / B):.3f}"
nb = int((o_all > 0).sum()); M["vbSignN"] = str(len(o_all)); M["vbSignBetter"] = str(nb)
M["vbSignP"] = f"={binomtest(nb, len(o_all)).pvalue:.3f}"
with open("tables/numbers_nb.tex", "w") as f:
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(M)
