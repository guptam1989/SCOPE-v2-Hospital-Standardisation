"""Decomposition of the SCOPE gain (PLAN_decomposition_power.md, E1).

usage (from ~/fragmm): decomp.py <kind>
writes results/decomp_<kind>.csv (site AUC and balanced accuracy per variant), results/decomp_<kind>_boot.csv
       and results/decomp_preds/<kind>_<site>.npz (test labels, patient groups and probabilities of every variant)
"""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed

os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope_rev import CFG, TEST_MIN, M_GATE, load, folds, gate, loho_weights, softmax_L, mauc, cluster_boot
from baselines import C_REG, EPS
from deconf import cell_weights, score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata

NJ = int(os.environ.get("NCPUS", "1"))
f_std = lambda Z: (Z - Z.mean(0)) / (Z.std(0) + EPS)
f_ctr = lambda Z: Z - Z.mean(0)
f_scl = lambda Z: Z / (Z.std(0) + EPS)
VARIANTS = {  # name: (transform, training hospitals transformed, test batch transformed)
    "erm": (None, "none", False),
    "full": (f_std, "all", True),
    "centre": (f_ctr, "all", True),
    "scale": (f_scl, "all", True),
    "train_only": (f_std, "all", False),
    "test_only": (f_std, "none", True),
    "mixed_only": (f_std, "mixed", True),
}
PAIRS = [(v, "erm") for v in VARIANTS if v != "erm"] + [("full", v) for v in VARIANTS if v not in ("erm", "full")]


def mixed_sites(y, s):
    return {v for v in np.unique(s) if (pd.Series(y[s == v]).value_counts() >= M_GATE).sum() >= 2}


def expert_v(X, tr, te, y, s, classes, variant):
    f, trs, tes = VARIANTS[variant]
    g = StandardScaler().fit(X[tr]); Z, Zt = g.transform(X[tr]), g.transform(X[te])
    ytr, s_tr = y[tr], s[tr]
    if f is not None and trs != "none":
        keep = mixed_sites(ytr, s_tr) if trs == "mixed" else set(np.unique(s_tr))
        Zn = Z.copy()
        for v in keep:
            Zn[s_tr == v] = f(Z[s_tr == v])
        Z = Zn
    if f is not None and tes:
        Zt = f(Zt)
    clf = LogisticRegression(C=C_REG, max_iter=5000).fit(Z, ytr, sample_weight=cell_weights(ytr, s_tr))
    out = np.full((te.sum(), len(classes)), -50.0)
    out[:, [classes.index(c) for c in clf.classes_]] = clf.predict_log_proba(Zt)
    return out


def one_fold(F, E, v, te, tr, y, s, classes):
    gated = gate(y[tr], s[tr])
    w, _ = loho_weights(F, E, tr, y, s, classes, "srcnorm" if gated else "erm")
    P = {}
    for name in VARIANTS:
        vv = name if gated else "erm"
        P[name] = softmax_L(sum(w[e] * expert_v(F[e], tr, te, y, s, classes, vv) for e in E))
    return v, P, gated, len(set(y[te]))


def main(kind):
    _, av, encs, _, _ = CFG[kind]
    F, y, s, g = load(kind, av, encs)
    groups = g if g is not None else np.arange(len(y)).astype(str)
    classes = sorted(set(y)); E = encs.split(",")
    fl = list(folds(y, s, TEST_MIN.get(kind, 0)))
    out = Parallel(n_jobs=min(NJ, len(fl)))(delayed(one_fold)(F, E, v, te, tr, y, s, classes) for v, te, tr in fl)
    rows, per = [], {}
    os.makedirs("results/decomp_preds", exist_ok=True)
    for (v, te, tr), (_, P, gated, nc) in zip(fl, out):
        per[v] = (y[te], groups[te], P)
        np.savez_compressed(f"results/decomp_preds/{kind}_{v}.npz", y=y[te].astype(str), g=groups[te].astype(str),
                            classes=np.array(classes), **P)
        rows.append(dict(kind=kind, site=v, gated=gated, n_classes=nc, n=int(te.sum()),
                         **{k: mauc(y[te], p, classes) for k, p in P.items()},
                         **{f"bacc_{k}": score(y[te], p, classes)["bacc"] for k, p in P.items()}))
        print(v, {k: round(rows[-1][k], 3) for k in VARIANTS}, flush=True)
    pd.DataFrame(rows).to_csv(f"results/decomp_{kind}.csv", index=False)
    B = pd.DataFrame([cluster_boot(per, a, b, classes, np.random.default_rng(1)) for a, b in PAIRS])
    # Holm within the collection
    o = np.argsort(B.p.values); m = len(o); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * B.p.values[j])); adj[j] = run
    B["p_holm"] = adj; B.insert(0, "kind", kind)
    B.to_csv(f"results/decomp_{kind}_boot.csv", index=False)
    print(B[["a", "b", "delta", "lo", "hi", "p", "p_holm"]].round(4).to_string(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
