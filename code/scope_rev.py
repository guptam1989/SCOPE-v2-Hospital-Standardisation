"""Revised SCOPE layer (DESIGN_scope_revision.md): artefact-only Phase 1 + training-only expert weighting.

usage (from ~/fragmm): scope_rev.py <kind> <loso|conf|all> [reps]
  kind in ct, camelyon, isic, fundus
writes results/rev_<kind>.json, results/rev_<kind>_boot.csv, results/rev_<kind>_conf.csv,
       results/rev_<kind>_sens.csv, results/rev_preds/<kind>_<site>.npz
"""
import itertools, json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed

os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import expert, t_std, C_REG, EPS
from deconf import cell_weights, score
from scope import load_feats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

M_GATE, W_FLOOR, B = 5, 0.02, 2000
NJ = int(os.environ.get("NCPUS", "1"))
CFG = {  # kind: (harmonised variant = SCOPE-v2 input, artefact-only variant = revised input, encoders, pos, neg)
    "ct": ("roi", "roi", "medsiglip,bclip", "COVID", "Normal"),
    "camelyon": ("stain", "raw", "uni2,phikon2,medsiglip,bclip", "tumor", "normal"),
    "isic": ("sog", "raw", "medsiglip,bclip", "malignant", "benign"),
    "fundus": ("fov", "raw", "medsiglip,bclip", "referable", "nonreferable"),
    "smdg": ("raw", "raw", "medsiglip,bclip", "glaucoma", "normal"),     # pre-registered confirmatory set
    "cxr": ("raw", "raw", "medsiglip,bclip", "abnormal", "normal"),      # pre-registered many-site set (PREREG_cxr.md)
}
TEST_MIN = {"smdg": 30, "cxr": 30}
MAX_TRIPLES = {"cxr": 30}       # PREREG_cxr.md: at most 30 ordered triples, drawn with seed 0
RHOS = {"cxr": (0.95, 1.0)}


# ------------------------------------------------------------------ helpers
def auc1(yb, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = yb.sum(); n0 = len(yb) - n1
    return (r[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def mauc(yt, P, classes):
    a = [auc1(yt == c, P[:, i]) for i, c in enumerate(classes) if 0 < (yt == c).sum() < len(yt)]
    return float(np.mean(a)) if a else np.nan


def gate(y, s, m=M_GATE):
    return any((pd.Series(y[s == v]).value_counts() >= m).sum() >= 2 for v in np.unique(s))


def softmax_L(L):
    P = np.exp(L - L.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)


def expert_L(F, e, tr, te, y, s, classes, mode):
    return expert(F[e][tr], y[tr], s[tr], F[e][te], classes, mode)[0]


def loho_weights(F, encs, tr, y, s, classes, mode):
    """Training-only expert weights: leave-one-training-hospital-out AUC of each expert (R2)."""
    inner = [v for v in np.unique(s[tr]) if (pd.Series(y[tr & (s == v)]).value_counts() >= M_GATE).sum() >= 2]
    aucs = {e: [] for e in encs}
    for v in inner:
        va = tr & (s == v)
        itr = tr & (s != v) & np.isin(y, list(set(y[va])))
        if len(set(y[itr])) < 2:
            continue
        m = "srcnorm" if (mode == "srcnorm" and gate(y[itr], s[itr])) else "erm"
        for e in encs:
            aucs[e].append(mauc(y[va], softmax_L(expert_L(F, e, itr, va, y, s, classes, m)), classes))
    if not any(aucs.values()):
        return {e: 1.0 / len(encs) for e in encs}, {}
    raw = {e: max(np.nanmean(a) - 0.5, W_FLOOR) if a else W_FLOOR for e, a in aucs.items()}
    z = sum(raw.values())
    return {e: raw[e] / z for e in encs}, {e: float(np.nanmean(a)) for e, a in aucs.items() if a}


def layer(F, encs, tr, te, y, s, classes, mode, weighted, gated=True):
    """mode 'erm' or 'srcnorm'; gated srcnorm falls back to erm when no training hospital holds two classes."""
    m = mode
    if mode == "srcnorm" and gated and not gate(y[tr], s[tr]):
        m = "erm"
    w, inner = loho_weights(F, encs, tr, y, s, classes, m) if weighted else ({e: 1.0 / len(encs) for e in encs}, {})
    L = sum(w[e] * expert_L(F, e, tr, te, y, s, classes, m) for e in encs)
    return softmax_L(L), w


def load(kind, var, encs):
    os.environ["ENCS"] = encs
    F, y, s, ids = load_feats(kind, var)
    groups = None
    if kind == "ct" and ids is not None and len(ids) == len(y):
        groups = np.asarray(ids).astype(str)
    elif kind == "camelyon":
        groups = np.load(f"features/camelyon_{var}_{encs.split(',')[0]}.npz", allow_pickle=True)["pid"].astype(str)
    return F, y, s, groups


def folds(y, s, kmin=0):
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20 or pd.Series(y[te]).value_counts().min() < kmin:
            continue
        yield v, te, ~te & np.isin(y, list(set(y[te])))


# ------------------------------------------------------------------ LOSO with factorial ablation
METHODS = {  # name: (input, mode, weighted)
    "erm_v2in": ("harm", "erm", False),
    "scope_v2": ("harm", "srcnorm", False),          # SCOPE-v2 configuration
    "scope_v2in_w": ("harm", "srcnorm", True),       # R2 only
    "erm_rev": ("art", "erm", False),
    "erm_rev_w": ("art", "erm", True),               # ERM with the same training-only weights (fair reference)
    "scope_rev_eq": ("art", "srcnorm", False),       # R1 only
    "scope_rev": ("art", "srcnorm", True),           # revised layer (R1 + R2)
}
PAIRS = [("scope_rev", "erm_rev"), ("scope_rev", "erm_rev_w"), ("scope_rev", "scope_v2"), ("scope_rev", "erm_v2in"),
         ("scope_rev_eq", "scope_v2"), ("scope_v2in_w", "scope_v2"), ("scope_rev", "scope_rev_eq")]


def cluster_boot(per, a, b, classes, rng):
    obs = np.nanmean([mauc(yt, P[a], classes) - mauc(yt, P[b], classes) for yt, g, P in per.values()])
    site = {v: mauc(yt, P[a], classes) - mauc(yt, P[b], classes) for v, (yt, g, P) in per.items()}
    bs = []
    for _ in range(B):
        d = []
        for yt, g, P in per.values():
            ug = np.unique(g); pick = rng.choice(ug, len(ug), replace=True)
            idx = np.concatenate([np.where(g == u)[0] for u in pick])
            if len(set(yt[idx])) < 2:
                continue
            d.append(mauc(yt[idx], P[a][idx], classes) - mauc(yt[idx], P[b][idx], classes))
        bs.append(np.mean(d))
    bs = np.array(bs)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(a=a, b=b, delta=obs, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=max(p, 1.0 / B) if p == 0 else p,
                **{f"site_{k}": v for k, v in site.items()})


def run_loso(kind):
    hv, av, encs, pos, neg = CFG[kind]
    Fh, yh, sh, gh = load(kind, hv, encs)
    Fa, ya, sa, ga = load(kind, av, encs)
    assert len(yh) == len(ya) and (yh == ya).all() and (sh == sa).all(), "rows differ"
    y, s = ya, sa; groups = ga if ga is not None else np.arange(len(y)).astype(str)
    classes = sorted(set(y)); E = encs.split(",")
    res, per, sens = {}, {}, []
    os.makedirs("results/rev_preds", exist_ok=True)
    rng = np.random.default_rng(0)
    for v, te, tr in folds(y, s, TEST_MIN.get(kind, 0)):
        P, W = {}, {}
        for name, (inp, mode, wtd) in METHODS.items():
            P[name], W[name] = layer(Fh if inp == "harm" else Fa, E, tr, te, y, s, classes, mode, wtd)
        res[v] = {k: score(y[te], p, classes) for k, p in P.items()}
        res[v]["_weights"] = {k: {e: round(x, 3) for e, x in w.items()} for k, w in W.items() if METHODS[k][2]}
        per[v] = (y[te], groups[te], P)
        np.savez_compressed(f"results/rev_preds/{kind}_{v}.npz", y=y[te].astype(str), classes=np.array(classes), **P)
        print(v, {k: round(r["auc"], 3) for k, r in res[v].items() if k[0] != "_"}, res[v]["_weights"].get("scope_rev"), flush=True)

        # sensitivity of the revised layer to the unlabelled batch
        w = W["scope_rev"]; idx = np.where(te)[0]
        mode = "srcnorm" if gate(y[tr], s[tr]) else "erm"
        exps = []
        for e in E:
            g = StandardScaler().fit(Fa[e][tr]); Z = g.transform(Fa[e][tr]); Zn = np.empty_like(Z)
            for u in np.unique(s[tr]):
                Zn[s[tr] == u] = t_std(Z[s[tr] == u]) if mode == "srcnorm" else Z[s[tr] == u]
            clf = LogisticRegression(C=C_REG, max_iter=5000).fit(Zn, y[tr], sample_weight=cell_weights(y[tr], s[tr]))
            exps.append((e, g, clf))

        def predict(rows, stat_rows):
            L = 0
            for e, g, clf in exps:
                Zs = g.transform(Fa[e][stat_rows]); Z = g.transform(Fa[e][rows])
                Lk = clf.predict_log_proba((Z - Zs.mean(0)) / (Zs.std(0) + EPS))
                o = np.full((len(rows), len(classes)), -50.0); o[:, [classes.index(c) for c in clf.classes_]] = Lk
                L = L + w[e] * o
            return softmax_L(L)

        for nt in (5, 10, 25, 50, 100, 200):
            if nt >= len(idx):
                continue
            for r in range(20):
                sub = rng.choice(idx, nt, replace=False)
                sens.append(dict(site=v, kind="n_t", x=nt, rep=r, **score(y[idx], predict(idx, sub), classes)))
        sens.append(dict(site=v, kind="n_t", x=len(idx), rep=0, **score(y[idx], predict(idx, idx), classes)))
        if len(set(y[te])) == 2:
            ip, ineg = idx[y[idx] == pos], idx[y[idx] != pos]
            Perm = P["erm_rev"]
            for pi in (0.1, 0.25, 0.5, 0.75, 0.9):
                for r in range(20):
                    k = int(round(200 * pi))
                    bb = np.r_[rng.choice(ip, k, replace=k > len(ip)), rng.choice(ineg, 200 - k, replace=200 - k > len(ineg))]
                    sens.append(dict(site=v, kind="prev_scope", x=pi, rep=r, **score(y[bb], predict(bb, bb), classes)))
                    sens.append(dict(site=v, kind="prev_erm", x=pi, rep=r, **score(y[bb], Perm[np.searchsorted(idx, bb)], classes)))
    json.dump(res, open(f"results/rev_{kind}.json", "w"), indent=1)
    pd.DataFrame(sens).to_csv(f"results/rev_{kind}_sens.csv", index=False)
    rows = [cluster_boot(per, a, b, classes, np.random.default_rng(1)) for a, b in PAIRS]
    pd.DataFrame(rows).to_csv(f"results/rev_{kind}_boot.csv", index=False)
    A = pd.DataFrame({v: {k: r["auc"] for k, r in d.items() if k[0] != "_"} for v, d in res.items()}); A["mean"] = A.mean(1)
    Bc = pd.DataFrame({v: {k: r["bacc"] for k, r in d.items() if k[0] != "_"} for v, d in res.items()}); Bc["mean"] = Bc.mean(1)
    print("AUC\n", A.round(3).to_string()); print("bAcc\n", Bc.round(3).to_string())
    print(pd.DataFrame(rows)[["a", "b", "delta", "lo", "hi", "p"]].round(4).to_string(), flush=True)


# ------------------------------------------------------------------ controlled confounding (same draws as carp.py)
def _conf_one(F, y, s, A, Bs, Cs, rho, r, pos, neg, classes, E):
    rng = np.random.default_rng(1000 * r + int(rho * 100))
    tr = []
    for cls, home, away in ((pos, A, Bs), (neg, Bs, A)):
        ih, ia = np.where((s == home) & (y == cls))[0], np.where((s == away) & (y == cls))[0]
        n = min(len(ih), len(ia), 200); nh = int(round(rho * n))
        tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
    trm = np.zeros(len(y), bool); trm[tr] = True
    te = (s == Cs) & np.isin(y, [pos, neg])
    out = []
    for name, mode, wtd, gated in (("erm_rev", "erm", False, True), ("srcnorm_rev_ungated", "srcnorm", False, False),
                                   ("scope_rev", "srcnorm", True, True)):
        P, _ = layer(F, E, trm, te, y, s, classes, mode, wtd, gated)
        out.append(dict(A=A, B=Bs, C=Cs, rho=rho, rep=r, method=name, **score(y[te], P, classes)))
    return out


def run_conf(kind, reps):
    hv, av, encs, pos, neg = CFG[kind]
    F, y, s, _ = load(kind, av, encs); E = encs.split(",")
    keep = np.isin(y, [pos, neg]); F = {k: v[keep] for k, v in F.items()}; y, s = y[keep], s[keep]
    classes = sorted({pos, neg})
    k = max(15, TEST_MIN.get(kind, 0))
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= k and ((s == v) & (y == neg)).sum() >= k]
    trip = list(itertools.permutations(both, 3))
    if kind in MAX_TRIPLES and len(trip) > MAX_TRIPLES[kind]:
        pick = np.random.default_rng(0).choice(len(trip), MAX_TRIPLES[kind], replace=False)
        trip = [trip[i] for i in sorted(pick)]
    jobs = [(A, Bs, C, rho, r) for A, Bs, C in trip for rho in RHOS.get(kind, (0.5, 0.7, 0.9, 0.95, 1.0)) for r in range(reps)]
    out = Parallel(n_jobs=NJ, max_nbytes=None)(delayed(_conf_one)(F, y, s, *j, pos, neg, classes, E) for j in jobs)
    df = pd.DataFrame([row for o in out for row in o]); df.to_csv(f"results/rev_{kind}_conf.csv", index=False)
    print(df.pivot_table(index="method", columns="rho", values="auc").round(3).to_string())
    print(df.pivot_table(index="method", columns="rho", values="bacc").round(3).to_string(), flush=True)


if __name__ == "__main__":
    kind, what = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    if what in ("loso", "all"):
        run_loso(kind)
    if what in ("conf", "all"):
        run_conf(kind, reps)
    print("done", flush=True)
