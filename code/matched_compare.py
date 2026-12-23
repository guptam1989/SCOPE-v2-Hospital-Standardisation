"""(1) Frozen-encoder linear probes on exactly the CNN task (COVID vs non-COVID, LargeCT, LOSO on
Morozov / Rahimzadeh / SPGC), saving patient-level predictions.
(2) Statistics over all prediction files: patient-level AUC with 95% bootstrap CI, paired DeLong test
of every model against IDA on the same patients.
usage: matched_compare.py <results_dir>"""
import os, sys, glob
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from deconf import ct_source

R = sys.argv[1]; os.makedirs(f"{R}/preds", exist_ok=True)
for enc in ["dinov2", "bclip"]:
    d = np.load(f"features/largect_{enc}.npz", allow_pickle=True)
    stems = np.load("features/largect_bclip.npz", allow_pickle=True)["pid"]
    sp = [ct_source(s) for s in stems]
    df = pd.DataFrame({"src": [a for a, _ in sp], "pid": [b for _, b in sp], "y": (d["cls"] == "COVID").astype(int)})
    G = df.groupby("pid"); X = np.stack([d["X"][ix].mean(0) for _, ix in G.indices.items()]); m = G.first()
    for s_ in ["Morozov", "Rahimzadeh", "SPGC"]:
        tr, te = (m.src != s_).values, (m.src == s_).values
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.05, max_iter=4000, class_weight="balanced").fit(sc.transform(X[tr]), m.y[tr])
        pd.DataFrame({"y": m.y[te], "p": clf.predict_proba(sc.transform(X[te]))[:, 1]}, index=m.index[te]) \
          .to_csv(f"{R}/preds/probe_{enc}_loso_{s_}_s0.csv")


def delong(y, p1, p2):
    """Paired DeLong test (Sun & Xu 2014). Returns auc1, auc2, p-value."""
    pos, neg = p1[y == 1], p1[y == 0]; pos2, neg2 = p2[y == 1], p2[y == 0]
    def v(a, b):
        psi = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
        return psi.mean(1), psi.mean(0), psi.mean()
    v10a, v01a, A = v(pos, neg); v10b, v01b, B = v(pos2, neg2)
    s10, s01 = np.cov(np.vstack([v10a, v10b])), np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(pos) + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(neg)
    z = (A - B) / np.sqrt(var) if var > 0 else 0.0
    return A, B, 2 * stats.norm.sf(abs(z))


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return np.percentile(a, [2.5, 97.5])


rows = []
files = glob.glob(f"{R}/preds/*.csv")
for site in ["Morozov", "Rahimzadeh", "SPGC"]:
    preds = {}
    for f in files:
        b = os.path.basename(f)[:-4]
        if f"loso_{site}_" not in b:
            continue
        model = b.split("_loso_")[0]
        preds.setdefault(model, []).append(pd.read_csv(f, index_col=0))
    if "cnn_ida" not in preds:
        continue
    ref = pd.concat(preds["cnn_ida"]).groupby(level=0).mean()          # seed-averaged IDA
    for model, L in sorted(preds.items()):
        P = pd.concat(L).groupby(level=0).mean().loc[ref.index]
        y, p = P.y.values.astype(int), P.p.values
        auc = roc_auc_score(y, p); lo, hi = boot_ci(y, p)
        _, _, pv = delong(y, p, ref.p.values) if model != "cnn_ida" else (0, 0, np.nan)
        rows.append(dict(site=site, model=model, n=len(y), auc=round(auc, 3), ci=f"[{lo:.3f}, {hi:.3f}]",
                         delong_p_vs_ida=pv, seeds=len(L)))
T = pd.DataFrame(rows); T.to_csv(f"{R}/stats_matched.csv", index=False)
print(T.to_string(index=False))
