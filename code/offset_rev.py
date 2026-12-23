"""Audit v7: label-free predictor of benefit for the FINAL layer (CPU only, exploratory).

For every leave-one-site-out fold of results_rev/rev_<kind>.json, the offset of the unseen site from the
pooled training mean, in training-standardised units (||mean z|| / sqrt(d)), averaged over the encoders of
the final layer, is compared with the AUC gain of scope_rev over erm_rev in that fold. Same statistic as the
exploratory analysis of the initial configuration (phase1_ablation.py). Reported:
  - Spearman over all folds of all six collections,
  - Spearman after centring offset and gain within each collection (removes collection-level differences),
  - Spearman on the development folds (CT, histology, dermoscopy, fundus) and, separately, on the folds of
    the two pre-registered collections (glaucoma, chest radiographs), as a replication check of the earlier
    exploratory result.
Writes results/offset_rev.csv and tables/numbers_off.tex.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats as st
os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope import load_feats
from scope_rev import CFG

DEV = ("ct", "camelyon", "isic", "fundus")
rows = []
for kind, (hv, av, encs, pos, neg) in CFG.items():
    res = json.load(open(f"results/rev_{kind}.json"))
    os.environ["ENCS"] = encs
    F, y, s = load_feats(kind, av)[:3]
    E = encs.split(",")
    for v, r in res.items():
        te = s == v
        tr = ~te & np.isin(y, list(set(y[te])))
        off = []
        for e in E:
            X = F[e]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Z = (X[te] - mu) / sd
            off.append(np.linalg.norm(Z.mean(0)) / np.sqrt(Z.shape[1]))
        rows.append(dict(data=kind, site=v, n=int(te.sum()), offset=float(np.mean(off)),
                         gain=r["scope_rev"]["auc"] - r["erm_rev"]["auc"]))
O = pd.DataFrame(rows); O.to_csv("results/offset_rev.csv", index=False); print(O.round(3).to_string())


def pv(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


M = {}
def put(tag, d):
    r, p = st.spearmanr(d.offset, d.gain)
    M[f"vOff{tag}N"] = str(len(d)); M[f"vOff{tag}Rho"] = f"{r:.2f}"; M[f"vOff{tag}P"] = pv(p)
    print(tag, len(d), round(r, 3), p)


put("All", O)
C = O.copy()
for c in ("offset", "gain"):
    C[c] = C[c] - C.groupby("data")[c].transform("mean")
put("Within", C)
put("Dev", O[O.data.isin(DEV)])
put("Reg", O[~O.data.isin(DEV)])
with open("tables/numbers_off.tex", "w") as f:
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(M)
