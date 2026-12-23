"""CARP: Confounding-Aware Robust Probing of frozen foundation embeddings.

Training (labelled sources)
  1. Global z-scoring per encoder.
  2. Two-way additive location model  z_i = a_{s(i)} + d_{y(i)} + e_i  (site effect a, class effect d, sum_c d_c = 0),
     fitted by alternating means on the training sources (ComBat-type location model with the class protected).
     The site effects are identifiable iff the bipartite site-class graph (edge: >= m cases of class c at site s)
     is connected; a disconnected graph closes the gate and the head is trained on pooled features.
  3. Per-site scale from the class-adjusted residuals; features (z - a_s) / sd_s.
  4. Optional Ledoit-Wolf whitening; L2 logistic regression with site x class balanced weights.
Test (one unseen source, no labels)
  5. Only the K-1 class proportions pi_t of the new source are unknown: a_t = mean(z) - sum_c pi_c d_c.
     Fixed-point EM: predict -> pi_t = mean posterior -> update a_t, sd_t -> repeat.
Ensemble
  6. Each encoder is processed separately and log-probabilities are averaged (encoder experts).

usage (from ~/fragmm): carp.py <ct|camelyon> <roi|stain|raw> <out.json> [reps]
"""
import itertools, json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deconf import cell_weights, score
from scope import load_feats

NJ = int(os.environ.get("NCPUS", "1"))
C_REG = float(os.environ.get("CARP_C", "0.05"))
M_EDGE = int(os.environ.get("CARP_M", "5"))
PRIMARY = os.environ.get("PRIMARY", "bclip")      # single-encoder variants reported in the benchmarks


# ---------------------------------------------------------------- identifiability
def site_class_graph(y, s, m=M_EDGE):
    """Edges (site, class) with >= m cases. Returns (connected, edge list)."""
    ct = pd.crosstab(s, y)
    edges = [(a, b) for a in ct.index for b in ct.columns if ct.loc[a, b] >= m]
    if not edges:
        return False, edges
    nodes = {("s", a) for a, _ in edges} | {("c", b) for _, b in edges}
    adj = {n: set() for n in nodes}
    for a, b in edges:
        adj[("s", a)].add(("c", b)); adj[("c", b)].add(("s", a))
    start = next(iter(nodes)); seen = {start}; stack = [start]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb); stack.append(nb)
    ncls = len({b for _, b in edges})
    return (len(seen) == len(nodes)) and ncls >= 2, edges


def additive_fit(Z, y, s, classes, iters=50):
    """Alternating least squares for z = a_s + d_c, sum_c d_c = 0 (balanced over classes)."""
    sites = np.unique(s)
    d = {c: np.zeros(Z.shape[1]) for c in classes}
    a = {v: Z[s == v].mean(0) for v in sites}
    for _ in range(iters):
        D = np.stack([d[c] for c in y])
        a_new = {v: (Z[s == v] - D[s == v]).mean(0) for v in sites}
        A = np.stack([a_new[v] for v in s])
        d_new = {c: (Z[y == c] - A[y == c]).mean(0) for c in classes}
        mu = np.mean([d_new[c] for c in classes], 0)
        d_new = {c: d_new[c] - mu for c in classes}
        a_new = {v: a_new[v] + mu for v in sites}
        delta = max(np.abs(a_new[v] - a[v]).max() for v in sites)
        a, d = a_new, d_new
        if delta < 1e-6:
            break
    return a, d


# ---------------------------------------------------------------- one encoder expert
class Expert:
    def __init__(self, mode="carp", whiten=False, em=False, C=C_REG):
        self.mode, self.whiten, self.em, self.C = mode, whiten, em, C

    def fit(self, X, y, s):
        self.g = StandardScaler().fit(X)
        Z = self.g.transform(X)
        self.classes_ = sorted(set(y))
        self.open = True
        if self.mode == "erm":
            self.open = False
        elif self.mode == "srcnorm":                              # plain per-site standardisation
            Zt = np.empty_like(Z)
            for v in np.unique(s):
                m = s == v
                Zt[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-2)
            Z = Zt
        else:                                                     # carp: class-protected site model
            ok, _ = site_class_graph(y, s)
            self.open = ok
            if ok:
                a, d = additive_fit(Z, y, s, self.classes_)
                self.d = np.stack([d[c] for c in self.classes_])
                R = Z - np.stack([a[v] for v in s]) - np.stack([d[c] for c in y])
                Zt = np.empty_like(Z)
                for v in np.unique(s):
                    m = s == v
                    Zt[m] = (Z[m] - a[v]) / (R[m].std(0) + 1e-2)
                Z = Zt
        if self.whiten:
            self.mu_w = Z.mean(0)
            cov = LedoitWolf().fit(Z - self.mu_w).covariance_
            ev, U = np.linalg.eigh(cov)
            self.W = U @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-6))) @ U.T
            Z = (Z - self.mu_w) @ self.W
        w = cell_weights(y, s)
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(Z, y, sample_weight=w)
        assert list(self.clf.classes_) == self.classes_

        # class-conditional score distributions on the (corrected) training data, for operating-point recovery
        S = self._scores(Z, pre=True)
        ycl = np.asarray(y)
        self.s_mu = np.stack([S[ycl == c].mean(0) for c in self.classes_])
        self.s_sd = np.stack([S[ycl == c].std(0) + 1e-3 for c in self.classes_])
        return self

    def _scores(self, Z, pre=False):
        """Linear class scores (K columns; binary -> [0, s])."""
        if self.whiten and not pre:
            Z = (Z - self.mu_w) @ self.W
        S = self.clf.decision_function(Z)
        if S.ndim == 1:
            S = np.stack([np.zeros_like(S), S], 1)
        return S

    def opr(self, S, iters=200):
        """Operating-point recovery: target scores follow sum_k pi_k N(mu_k + c, sd_k^2) with class shapes known
        from training; EM estimates the score shift c and the class proportions pi without labels."""
        K = len(self.classes_)
        pi = np.full(K, 1.0 / K)
        c = S.mean(0) - pi @ self.s_mu
        for _ in range(iters):
            ll = np.stack([np.log(pi[k] + 1e-12) - 0.5 * (((S - c - self.s_mu[k]) / self.s_sd[k]) ** 2).sum(1)
                           - np.log(self.s_sd[k]).sum() for k in range(K)], 1)
            R = np.exp(ll - ll.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)
            pi_new = np.clip(R.mean(0), 1e-3, None); pi_new /= pi_new.sum()
            wsum = sum(R[:, [k]] / self.s_sd[k] ** 2 for k in range(K))
            c_new = sum(R[:, [k]] * (S - self.s_mu[k]) / self.s_sd[k] ** 2 for k in range(K)).sum(0) / wsum.sum(0)
            done = np.abs(c_new - c).max() < 1e-5 and np.abs(pi_new - pi).max() < 1e-5
            c, pi = c_new, pi_new
            if done:
                break
        self.pi_hat, self.c_hat = pi, c
        return S - c

    def predict_log_proba(self, X):
        """X: unlabelled cases of ONE unseen source."""
        Z0 = self.g.transform(X)
        Z = Z0
        if self.mode == "srcnorm" or (self.mode == "carp" and self.open):
            Z = (Z0 - Z0.mean(0)) / (Z0.std(0) + 1e-2)
        S = self._scores(Z)
        if self.em:
            S = self.opr(S)
            if self.mode == "carp" and self.open:
                # second pass: class-adjusted location and within-class scale of the new site, as in training
                L = S - S.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
                Zr = Z0 - P @ self.d
                a = Zr.mean(0)                                       # a_t = mean(z - d_y)
                S = self.opr(self._scores((Z0 - a) / (Zr.std(0) + 1e-2)))
        S = S - S.max(1, keepdims=True)
        return S - np.log(np.exp(S).sum(1, keepdims=True))


def ensemble(F, encs, tr, te, y, s, classes, **kw):
    Ls = []
    for e in encs:
        m = Expert(**kw).fit(F[e][tr], y[tr], s[tr])
        L = m.predict_log_proba(F[e][te])
        out = np.full((te.sum(), len(classes)), -50.0)
        for j, c in enumerate(m.classes_):
            out[:, classes.index(c)] = L[:, j]
        Ls.append(out)
    L = np.mean(Ls, 0)
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def methods(F):
    encs = sorted(F)
    Fc = dict(F); Fc["concat"] = np.hstack([StandardScaler().fit_transform(F[k]) for k in encs])
    M = {}
    for mode in ("erm", "srcnorm", "carp"):
        for tag, em in (("", False), ("+opr", True)):
            M[f"{mode}{tag}_concat"] = (Fc, ["concat"], dict(mode=mode, em=em))
            M[f"{mode}{tag}_ens"] = (Fc, encs, dict(mode=mode, em=em))
            for e in encs:
                M[f"{mode}{tag}_{e}"] = (Fc, [e], dict(mode=mode, em=em))
    M["carp+opr+wh_ens"] = (Fc, encs, dict(mode="carp", whiten=True, em=True))
    M[f"carp+opr+wh_{PRIMARY}"] = (Fc, [PRIMARY], dict(mode="carp", whiten=True, em=True))
    M[f"erm+wh_{PRIMARY}"] = (Fc, [PRIMARY], dict(mode="erm", whiten=True))
    return M


def _auc(y, P, classes):
    from sklearn.metrics import roc_auc_score
    a = [roc_auc_score(y == c, P[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a)) if a else np.nan


def auto_candidates(F):
    encs = sorted(F)
    C = {}
    for mode in ("erm", "srcnorm"):
        for e in encs:
            C[f"{mode}_{e}"] = ([e], dict(mode=mode))
        if len(encs) > 1:
            C[f"{mode}_ens"] = (encs, dict(mode=mode))
    return C


def auto_select(F, tr, y, s, classes, m=M_EDGE):
    """Training-only choice of correction and encoder(s): nested leave-one-training-source-out AUC over the
    training sources that hold >= m cases of two classes. srcnorm is a candidate only when the gate is open."""
    gate = any((pd.Series(y[tr & (s == v)]).value_counts() >= m).sum() >= 2 for v in np.unique(s[tr]))
    C = auto_candidates(F)
    if not gate:
        C = {k: v for k, v in C.items() if k.startswith("erm")}
    inner = [v for v in np.unique(s[tr]) if (pd.Series(y[tr & (s == v)]).value_counts() >= m).sum() >= 2]
    scores = {}
    for k, (encs, kw) in C.items():
        a = []
        for v in inner:
            va = tr & (s == v)
            itr = tr & (s != v)
            if len(set(y[itr])) < 2:
                continue
            P = ensemble(F, encs, itr, va, y, s, classes, **kw)
            a.append(_auc(y[va], P, classes))
        scores[k] = float(np.nanmean(a)) if a else np.nan
    if all(np.isnan(v) for v in scores.values()):     # no inner fold possible: default, gate decides correction
        best = ("srcnorm_ens" if gate else "erm_ens") if len(F) > 1 else (f"{'srcnorm' if gate else 'erm'}_{sorted(F)[0]}")
    else:
        best = max(scores, key=lambda k: -np.inf if np.isnan(scores[k]) else scores[k])
    return best, C.get(best, auto_candidates(F)[best]), scores, gate


def run_all(M, tr, te, y, s, classes, names=None):
    out = {}
    for k, (Fx, encs, kw) in M.items():
        if names is not None and k not in names:
            continue
        out[k] = ensemble(Fx, encs, tr, te, y, s, classes, **kw)
    if names is None or "auto" in names:
        Fb = {k: v for k, v in next(iter(M.values()))[0].items() if k != "concat"}
        best, (encs, kw), sc, gate = auto_select(Fb, tr, y, s, classes)
        out["auto"] = ensemble(Fb, encs, tr, te, y, s, classes, **kw)
        out["auto+opr"] = ensemble(Fb, encs, tr, te, y, s, classes, **dict(kw, em=True)) if kw["mode"] != "erm" else out["auto"]
        AUTO_LOG.append(dict(choice=best, gate=gate, **{f"in_{k}": round(v, 4) for k, v in sc.items()}))
    return out


AUTO_LOG = []


# ---------------------------------------------------------------- protocols
def loso(F, y, s, tag, ids=None):
    classes = sorted(set(y)); M = methods(F); res = {}
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))
        P = run_all(M, tr, te, y, s, classes)
        res[v] = {k: score(y[te], p, classes) for k, p in P.items()}
        os.makedirs("results/carp_preds", exist_ok=True)
        extra = {"pid": np.asarray(ids)[te].astype(str)} if ids is not None else {}
        np.savez_compressed(f"results/carp_preds/{tag}_{v}.npz", y=y[te].astype(str), classes=np.array(classes), **extra, **P)
        res[v]["_auto"] = AUTO_LOG[-1]
        print("AUTO", v, AUTO_LOG[-1], flush=True)
    return res


CONF_NAMES = [f"{m}{t}_{e}" for m in ("erm", "srcnorm", "carp") for t in ("", "+opr") for e in ("concat", "ens", PRIMARY)] + ["auto", "auto+opr"]


def _conf_one(F, y, s, A, B, Cs, rho, r, pos, neg, classes):
    rng = np.random.default_rng(1000 * r + int(rho * 100))
    tr = []
    for cls, home, away in ((pos, A, B), (neg, B, A)):
        ih, ia = np.where((s == home) & (y == cls))[0], np.where((s == away) & (y == cls))[0]
        n = min(len(ih), len(ia), 200)
        nh = int(round(rho * n))
        tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
    trm = np.zeros(len(y), bool); trm[tr] = True
    te = (s == Cs) & np.isin(y, [pos, neg])
    M = methods(F)
    P = run_all(M, trm, te, y, s, classes, names=[n for n in CONF_NAMES if n in M or n.startswith("auto")])
    return [dict(A=A, B=B, C=Cs, rho=rho, rep=r, method=k, **score(y[te], p, classes)) for k, p in P.items()]


def confounded(F, y, s, pos, neg, rhos=(0.5, 0.7, 0.9, 0.95, 1.0), reps=2):
    keep = np.isin(y, [pos, neg]); F = {k: v[keep] for k, v in F.items()}; y, s = y[keep], s[keep]
    classes = sorted({pos, neg})
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= 15 and ((s == v) & (y == neg)).sum() >= 15]
    jobs = [(A, B, C, rho, r) for A, B, C in itertools.permutations(both, 3) for rho in rhos for r in range(reps)]
    out = Parallel(n_jobs=NJ, max_nbytes=None)(delayed(_conf_one)(F, y, s, *j, pos, neg, classes) for j in jobs)
    return pd.DataFrame([row for o in out for row in o])


def _bridge_one(F, y, s, A, B, D, Cs, k, r, pos, neg, classes):
    """Disease cases only from A, controls only from B, k cases of each class from a bridge site D; test on C."""
    rng = np.random.default_rng(7919 * r + 31 * k)
    tr = []
    for cls, home in ((pos, A), (neg, B)):
        ih = np.where((s == home) & (y == cls))[0]
        tr += list(rng.choice(ih, min(len(ih), 200), replace=False))
    for cls in (pos, neg):
        idd = np.where((s == D) & (y == cls))[0]
        tr += list(rng.choice(idd, min(k, len(idd)), replace=False))
    trm = np.zeros(len(y), bool); trm[tr] = True
    te = (s == Cs) & np.isin(y, [pos, neg])
    M = methods(F)
    P = run_all(M, trm, te, y, s, classes, names=[n for n in CONF_NAMES if n in M or n.startswith("auto")])
    return [dict(A=A, B=B, D=D, C=Cs, k=k, rep=r, method=m, **score(y[te], p, classes)) for m, p in P.items()]


def bridge(F, y, s, pos, neg, ks=(0, 5, 10, 20, 40), reps=2):
    keep = np.isin(y, [pos, neg]); F = {kk: v[keep] for kk, v in F.items()}; y, s = y[keep], s[keep]
    classes = sorted({pos, neg})
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= 45 and ((s == v) & (y == neg)).sum() >= 45]
    print("bridge sources:", both, flush=True)
    jobs = [(A, B, D, C, k, r) for A, B, D, C in itertools.permutations(both, 4) for k in ks for r in range(reps)]
    out = Parallel(n_jobs=NJ, max_nbytes=None)(delayed(_bridge_one)(F, y, s, *j, pos, neg, classes) for j in jobs)
    return pd.DataFrame([row for o in out for row in o])


if __name__ == "__main__":
    kind, var, out = sys.argv[1:4]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    F, y, s, ids = load_feats(kind, var)
    ids = ids if ids is not None and len(ids) == len(y) else None
    print(kind, var, {k: v.shape for k, v in F.items()}); print(pd.crosstab(s, y), flush=True)
    res = loso(F, y, s, f"{kind}_{var}", ids=ids)
    json.dump(res, open(out, "w"), indent=1)
    lo = pd.DataFrame({v: {k: r["auc"] for k, r in d.items() if k[0] != "_"} for v, d in res.items()})
    lb = pd.DataFrame({v: {k: r["bacc"] for k, r in d.items() if k[0] != "_"} for v, d in res.items()})
    lo["mean"] = lo.mean(1); lb["mean"] = lb.mean(1)
    print("LOSO AUC\n", lo.round(3).sort_values("mean").to_string()); print("LOSO bAcc\n", lb.round(3).sort_values("mean").to_string(), flush=True)
    pos, neg = {"ct": ("COVID", "Normal"), "camelyon": ("tumor", "normal"), "isic": ("malignant", "benign"), "fundus": ("referable", "nonreferable"), "matched": ("COVID", "NonCOVID")}[kind]
    if os.environ.get("BRIDGE"):
        bf = bridge(F, y, s, pos, neg)
        bf.to_csv(out.replace(".json", "_bridge.csv"), index=False)
        print(bf.pivot_table(index="method", columns="k", values="auc").round(3).to_string())
    if reps > 0:
        pos, neg = {"ct": ("COVID", "Normal"), "camelyon": ("tumor", "normal"), "isic": ("malignant", "benign"), "fundus": ("referable", "nonreferable")}[kind]
        df = confounded(F, y, s, pos, neg, reps=reps)
        df.to_csv(out.replace(".json", "_conf.csv"), index=False)
        print(df.pivot_table(index="method", columns="rho", values="auc").round(3).to_string())
        print(df.pivot_table(index="method", columns="rho", values="bacc").round(3).to_string())
    print("done", flush=True)
