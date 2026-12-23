"""De-confounding experiments on frozen features (CT) or tabular labs.

Methods
  erm      : standardized logistic regression
  rw       : (source, class) cell re-weighting
  erase    : remove all linearly decodable source directions (global, label-blind)
  wisce    : proposed - Within-class Source Contrast Erasure: estimate source directions from
             source-mean differences *inside each class* (label-free acquisition signal), project
             them out, then re-weighted logistic regression.
Protocols
  loso     : leave-one-source-out on sources that contain >=2 classes
  conf     : controlled confounding: two training sources A,B with COVID drawn from A and
             Normal from B with probability rho, test on a held-out source C (all patients).
"""
import re, sys, json, itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

rng0 = np.random.default_rng(0)


# ---------------------------------------------------------------- data
def ct_source(stem):
    s = stem[2:] if stem.startswith("?_") else stem
    m = re.match(r"^\d+_([A-Za-z]+)_(.*)$", s)
    if m:
        src, rest = m.group(1), m.group(2)
        pm = re.search(r"patient(\d+)", rest) or re.search(r"study_(\d+)", rest)
        return src, f"{src}:{pm.group(1) if pm else re.sub(r'[-_][a-z0-9]{1,3}$', '', rest)}"
    for pat in (r"^(P\d+)", r"^(cap\d+)", r"^(cp\d+)", r"^(normal\d+)", r"^(N\d+)"):
        m = re.match(pat, s)
        if m:
            return "SPGC", "SPGC:" + m.group(1)
    return "other", s


def load_ct(paths):
    Xs, dfs = [], []
    for path in paths.split(","):
        d = np.load(path, allow_pickle=True)
        if "CCCCII" in set(d["src"]):
            srcs, pids = list(d["src"]), list(d["pid"])
        else:
            stems = d["pid"]
            canon = path.replace("_dinov2.npz", "_bclip.npz")
            if canon != path:  # DINOv2 file stored truncated ids: take full stems from the aligned BiomedCLIP file
                c = np.load(canon, allow_pickle=True)
                assert len(c["pid"]) == len(stems) and (c["cls"] == d["cls"]).all(), "feature files not aligned"
                stems = c["pid"]
            srcs, pids = zip(*[ct_source(p) for p in stems])
        Xs.append(d["X"]); dfs.append(pd.DataFrame({"pid": pids, "src": srcs, "y": d["cls"]}))
    Xall, df = np.concatenate(Xs), pd.concat(dfs, ignore_index=True)
    P = df.groupby("pid", sort=True)
    X = np.stack([Xall[ix].mean(0) for _, ix in P.indices.items()])
    meta = P.first().reset_index()
    return X, meta.y.values, meta.src.values


def harmonize(df, v, site="country", ref="China"):
    """Label-free unit harmonisation.
    1) differential counts reported as % (median > 3 for LY/MO/EO/BA, > 20 for NE) -> count = % * WBC / 100
    2) per site & analyte, rescale by the power of ten that brings the site median closest to the reference
       site median (class-mix shifts are far smaller than 10x, so the snap is robust to confounding)."""
    df = df.copy()
    for ab, thr in (("LY", 3), ("MO", 3), ("EO", 3), ("BA", 3), ("NE", 20)):
        c = f"v_{ab}"
        if c not in df or "v_WBC" not in df:
            continue
        for s_, g in df.groupby(site):
            if g[c].notna().sum() >= 10 and g[c].median() > thr:
                df.loc[g.index, c] = g[c] * g["v_WBC"] / 100.0
    log = []
    for c in v:
        r = df.loc[df[site] == ref, c].median()
        if not np.isfinite(r) or r <= 0:
            continue
        for s_, g in df.groupby(site):
            m = g[c].median()
            if g[c].notna().sum() >= 10 and np.isfinite(m) and m > 0:
                k = np.round(np.log10(r / m))
                if k != 0:
                    df.loc[g.index, c] = g[c] * 10 ** k
                    log.append((c, s_, int(k)))
    print("harmonisation rescalings:", log)
    return df


def load_lab(path, harm=True, miss_ind=False):
    df = pd.read_csv(path, low_memory=False)
    df = df[df.label.isin(["COVID", "CAP", "NonPneumoniaControl"])]
    v = [c for c in df.columns if c.startswith("v_") and df[c].notna().mean() >= 0.2]
    if harm:
        df = harmonize(df, v)
    X = df[v + ["age"]].copy()
    M = X.isna().astype(float).add_prefix("m_")          # missingness indicators (the shortcut channel)
    if not miss_ind:
        M = M.iloc[:, :0]
    X = np.log1p(X.clip(lower=0)).fillna(X.median()).values
    X = np.hstack([X, M.values, (df.sex == "Male").values[:, None].astype(float)])
    y = df.label.replace({"NonPneumoniaControl": "Normal"}).values
    return X, y, df.country.values


# ---------------------------------------------------------------- methods
def cell_weights(y, s):
    k = pd.Series(list(zip(y, s)))
    w = 1.0 / k.map(k.value_counts()).values
    return w * len(w) / w.sum()


def source_directions(Z, y, s, within_class=True, k=None, var=0.95):
    rows = []
    groups = [(c,) for c in np.unique(y)] if within_class else [None]
    for g in groups:
        idx = (y == g[0]) if g else np.ones(len(y), bool)
        srcs = [v for v in np.unique(s[idx]) if (idx & (s == v)).sum() >= 3]
        if len(srcs) < 2:
            continue
        mu = Z[idx].mean(0)
        for v in srcs:
            rows.append(Z[idx & (s == v)].mean(0) - mu)
    if not rows:
        return np.zeros((Z.shape[1], 0))
    U, S, _ = np.linalg.svd(np.array(rows).T, full_matrices=False)
    keep = k or max(1, int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), var) + 1))
    return U[:, :keep]


def fit_predict(method, Xtr, ytr, str_, Xte, classes):
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    w = None
    if method in ("rw", "wisce"):
        w = cell_weights(ytr, str_)
    if method in ("erase", "wisce"):
        U = source_directions(Ztr, ytr, str_, within_class=(method == "wisce"))
        Ztr, Zte = Ztr - Ztr @ U @ U.T, Zte - Zte @ U @ U.T
    m = LogisticRegression(C=0.05, max_iter=4000).fit(Ztr, ytr, sample_weight=w)
    P = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(m.classes_):
        P[:, classes.index(c)] = m.predict_proba(Zte)[:, j]
    return P


def score(yte, P, classes):
    present = [c for c in classes if (yte == c).any()]
    r = {"n": int(len(yte)), "bacc": float(balanced_accuracy_score(yte, np.array(classes)[P.argmax(1)]))}
    aucs = [roc_auc_score(yte == c, P[:, classes.index(c)]) for c in present if 0 < (yte == c).sum() < len(yte)]
    r["auc"] = float(np.mean(aucs)) if aucs else float("nan")
    return r


METHODS = ["erm", "rw", "erase", "wisce"]


def loso(X, y, s, classes):
    out = {}
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))   # train only on classes present at test site
        out[v] = {m: score(y[te], fit_predict(m, X[tr], y[tr], s[tr], X[te], classes), classes) for m in METHODS}
    return out


def confounded(X, y, s, classes, pos="COVID", neg="Normal", rhos=(0.5, 0.7, 0.9, 0.95, 1.0), reps=10):
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= 15 and ((s == v) & (y == neg)).sum() >= 15]
    res = []
    for A, B, C in itertools.permutations(both, 3):
        for rho in rhos:
            for r in range(reps):
                rng = np.random.default_rng(1000 * r + int(rho * 100))
                tr = []
                for cls, home, away in ((pos, A, B), (neg, B, A)):
                    ih, ia = np.where((s == home) & (y == cls))[0], np.where((s == away) & (y == cls))[0]
                    n = min(len(ih), len(ia), 200)
                    nh = int(round(rho * n))
                    tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
                tr = np.array(tr)
                te = np.where((s == C) & np.isin(y, [pos, neg]))[0]
                for m in METHODS:
                    sc = score(y[te], fit_predict(m, X[tr], y[tr], s[tr], X[te], classes), classes)
                    res.append(dict(A=A, B=B, C=C, rho=rho, rep=r, method=m, **sc))
    return pd.DataFrame(res)


if __name__ == "__main__":
    kind, path, out = sys.argv[1:4]
    if kind == "ct":
        X, y, s = load_ct(path)
    else:
        X, y, s = load_lab(path, harm=(kind != "lab_raw"), miss_ind=("miss" in kind))
    classes = sorted(set(y))
    print(kind, "patients", len(y), "features", X.shape[1])
    print(pd.crosstab(s, y))
    res = {"loso": loso(X, y, s, classes)}
    for v, r in res["loso"].items():
        print("LOSO", v, {m: (round(r[m]["auc"], 3), round(r[m]["bacc"], 3)) for m in METHODS})
    df = confounded(X, y, s, classes)
    df.to_csv(out.replace(".json", "_conf.csv"), index=False)
    print("\nControlled confounding (mean over source triplets x reps): AUC")
    print(df.pivot_table(index="rho", columns="method", values="auc", aggfunc="mean")[METHODS].round(3))
    print("balanced accuracy")
    print(df.pivot_table(index="rho", columns="method", values="bacc", aggfunc="mean")[METHODS].round(3))
    json.dump(res, open(out, "w"), indent=1)
