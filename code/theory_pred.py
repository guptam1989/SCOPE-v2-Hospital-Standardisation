"""Theory-derived predictor of benefit (PLAN_theory_predictor.md, fixed 2026-12-22 before the run).
For every LOSO fold of the final layer, the loss of pooled training predicted by the additive model is computed from
the training data only and correlated with the observed gain auc(scope_rev) - auc(erm_rev).
Writes results/theory_pred.csv and tables/numbers_tp.tex (\\vp...)."""
import json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.covariance import LedoitWolf
os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope_rev import CFG, load

K, MMIN, NPERM = 64, 5, 10000
DEV = ("ct", "camelyon", "isic", "fundus")


def predicted_loss(X, y, s, pos, neg):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    k = min(K, len(Z) - 1); P = Z @ Vt[:k].T
    hs = np.unique(s)
    diffs = [P[(s == h) & (y == pos)].mean(0) - P[(s == h) & (y == neg)].mean(0)
             for h in hs if ((s == h) & (y == pos)).sum() >= MMIN and ((s == h) & (y == neg)).sum() >= MMIN]
    if not diffs:
        return np.nan
    D = np.mean(diffs, 0)
    R = P.copy()
    for h in hs:
        for c in (pos, neg):
            m = (s == h) & (y == c)
            if m.any():
                R[m] -= P[m].mean(0)
    Sig = LedoitWolf().fit(R).covariance_
    A, haspos, hasneg = [], [], []
    for h in hs:
        m = s == h; pi = (y[m] == pos).mean()
        A.append(P[m].mean(0) - pi * D); haspos.append(pi > 0); hasneg.append(pi < 1)
    A = np.array(A); haspos, hasneg = np.array(haspos), np.array(hasneg)
    Sa = np.cov(A.T, bias=True) if len(hs) > 1 else np.zeros((k, k))
    cE = D + A[haspos].mean(0) - A[hasneg].mean(0)
    w = np.linalg.solve(Sig + Sa, cE)
    d2 = D @ np.linalg.solve(Sig, D)
    aE = norm.cdf((w @ D) / np.sqrt(2 * w @ Sig @ w))
    return float(norm.cdf(np.sqrt(d2) / np.sqrt(2)) - aE)


rows = []
for kind, (hv, av, encs, pos, neg) in CFG.items():
    res = json.load(open(f"results/rev_{kind}.json"))
    F, y, s, _ = load(kind, av, encs); E = encs.split(",")
    for v, r in res.items():
        te = s == v
        tr = ~te & np.isin(y, [pos, neg]) & np.isin(y, list(set(y[te])))
        L = [predicted_loss(F[e][tr], y[tr], s[tr], pos, neg) for e in E]
        rows.append(dict(data=kind, site=v, pred_loss=float(np.nanmean(L)), gain=r["scope_rev"]["auc"] - r["erm_rev"]["auc"]))
        print(kind, v, np.round(L, 4), round(rows[-1]["gain"], 4), flush=True)
O = pd.DataFrame(rows); O.to_csv("results/theory_pred.csv", index=False)

rng = np.random.default_rng(0)
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
M = {}


def test(tag, d):
    d = d.dropna()
    r = spearmanr(d.pred_loss, d.gain).correlation
    perm = np.array([spearmanr(rng.permutation(d.pred_loss.values), d.gain).correlation for _ in range(NPERM)])
    p = (1 + (perm >= r).sum()) / (NPERM + 1)
    M[f"vp{tag}N"] = str(len(d)); M[f"vp{tag}Rho"] = f"{r:.2f}"; M[f"vp{tag}P"] = "<0.001" if p < 0.001 else f"={p:.3f}"
    print(tag, len(d), round(r, 3), p, flush=True)


test("All", O)
C = O.copy()
for c in ("pred_loss", "gain"):
    C[c] = C[c] - C.groupby("data")[c].transform("mean")
test("Within", C)
test("NoCc", O[O.site != "CCCCII"])
test("Reg", O[~O.data.isin(DEV)])
M["vpCcPred"] = f"{O.loc[O.site == 'CCCCII', 'pred_loss'].iloc[0]:.3f}"
M["vpMedPred"] = f"{O.pred_loss.median():.3f}"
with open("tables/numbers_tp.tex", "w") as f:
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(M)
