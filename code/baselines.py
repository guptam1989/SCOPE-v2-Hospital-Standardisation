"""Option B: established baselines on the cached frozen features, with exactly the LOSO folds of carp.py.

All linear baselines use the same balanced L2 logistic expert (C = 0.05, site x class weights) per encoder and
average the experts in log-probability, so that they differ from SCOPE-v2 only in how the hospital is handled.
  erm_ens        pooled training, no correction (reference)
  srcnorm_ens    SCOPE-v2 (gate open in every natural fold)
  adabn_ens      ERM training, test hospital standardised with its own batch statistics (AdaBN-style)
  combat_ens     empirical-Bayes ComBat location/scale per site (no covariates), unseen site estimated the same way
  coral_ens      CORAL: each site whitened by its own shrunk covariance and re-coloured to the pooled training one
  tent_ens       AdaBN + entropy minimisation of a per-dimension affine map on the test hospital (TENT)
  erm+em_ens     ERM + Saerens EM prior correction at the test hospital (label-shift baseline)
  srcnorm+em_ens SCOPE-v2 + Saerens EM prior correction
  mlp/groupdro/dann_concat  deep heads (deep_heads.py) on the concatenated embedding, 3 seeds averaged
  zeroshot_<enc> zero-shot image-text scoring (needs features/text_<kind>_<enc>.npz from zeroshot_text.py)
Sensitivity of SCOPE-v2 to the unlabelled test batch:
  n_t  : test statistics from a random subset of n_t cases, applied to all cases (20 draws)
  prev : a batch of 200 cases drawn at prevalence pi, standardised with its own statistics (20 draws)
usage (from ~/fragmm): baselines.py <kind> <variant> <out_prefix>
writes <out_prefix>.json, <out_prefix>_sens.csv, results/base_preds/<kind>_<variant>_<site>.npz
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deconf import cell_weights, score
from scope import load_feats

C_REG, EPS = 0.05, 1e-2
TEST_MIN = int(os.environ.get("TEST_MIN", "0"))       # minimum cases per class of a test site (30 for SMDG, pre-registered)
NO_TORCH = bool(os.environ.get("NO_TORCH"))          # local smoke tests only


# ------------------------------------------------------------------ site transforms (fit on one site's data)
def t_std(Z):
    return (Z - Z.mean(0)) / (Z.std(0) + EPS)


def t_combat(Z, it=30):
    """Empirical-Bayes ComBat (Johnson et al. 2007) without covariates: the location/scale of a site are shrunk
    towards hyper-priors estimated across the features of that site, so an unseen site is handled identically."""
    n = len(Z)
    gh, dh = Z.mean(0), Z.var(0) + 1e-6
    gbar, t2 = gh.mean(), gh.var() + 1e-8
    m, v = dh.mean(), dh.var() + 1e-8
    a, b = (2 * v + m ** 2) / v, (m * v + m ** 3) / v
    g, d = gh.copy(), dh.copy()
    for _ in range(it):
        g = (t2 * n * gh + d * gbar) / (t2 * n + d)
        d = (0.5 * ((Z - g) ** 2).sum(0) + b) / (n / 2 + a - 1)
    return (Z - g) / np.sqrt(d)


def _msqrt(C, inv=False):
    ev, U = np.linalg.eigh(C)
    ev = np.maximum(ev, 1e-6)
    return (U * (ev ** (-0.5 if inv else 0.5))) @ U.T


def t_coral(Z, Ct_half):
    C = LedoitWolf().fit(Z).covariance_
    return (Z - Z.mean(0)) @ _msqrt(C, inv=True) @ Ct_half


# ------------------------------------------------------------------ one expert with a given site transform
def expert(Xtr, ytr, str_, Xte, classes, mode):
    g = StandardScaler().fit(Xtr)
    Z, Zt = g.transform(Xtr), g.transform(Xte)
    if mode in ("srcnorm", "combat", "coral"):
        if mode == "coral":
            Ch = _msqrt(LedoitWolf().fit(Z).covariance_)
            f = lambda A: t_coral(A, Ch)
        else:
            f = t_std if mode == "srcnorm" else t_combat
        Zn = np.empty_like(Z)
        for v in np.unique(str_):
            Zn[str_ == v] = f(Z[str_ == v])
        Z, Zt = Zn, f(Zt)
    elif mode in ("adabn", "tent"):
        Zt = t_std(Zt) * Z.std(0) + Z.mean(0)          # test batch moments mapped to the pooled training moments
    w = cell_weights(ytr, str_)
    clf = LogisticRegression(C=C_REG, max_iter=5000).fit(Z, ytr, sample_weight=w)
    if mode == "tent":
        Zt = _tent(clf, Zt)
    L = clf.predict_log_proba(Zt)
    out = np.full((len(Xte), len(classes)), -50.0)
    out[:, [classes.index(c) for c in clf.classes_]] = L
    prior = pd.Series(w).groupby(np.asarray(ytr)).sum()
    prior = np.array([prior.get(c, 1e-6) for c in classes]); prior = prior / prior.sum()
    return out, prior


def _tent(clf, Zt, steps=10, lr=1e-3):
    import torch
    torch.set_num_threads(int(os.environ.get("NCPUS", "1")))
    W = torch.tensor(clf.coef_, dtype=torch.float32); b = torch.tensor(clf.intercept_, dtype=torch.float32)
    X = torch.tensor(Zt, dtype=torch.float32)
    gam = torch.ones(X.shape[1], requires_grad=True); bet = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.Adam([gam, bet], lr=lr)
    for _ in range(steps):
        s = (X * gam + bet) @ W.T + b
        if s.shape[1] == 1:
            s = torch.cat([torch.zeros_like(s), s], 1)
        p = torch.softmax(s, 1)
        ent = -(p * torch.log(p + 1e-12)).sum(1).mean()
        opt.zero_grad(); ent.backward(); opt.step()
    return (X * gam + bet).detach().numpy()


def saerens(P, prior, it=100):
    pi = prior.copy()
    for _ in range(it):
        Q = P * (pi / prior); Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < 1e-6:
            break
        pi = new
    return Q


def ens(F, encs, tr, te, y, s, classes, mode, em=False):
    Ls, pri = [], None
    for e in encs:
        L, pri = expert(F[e][tr], y[tr], s[tr], F[e][te], classes, mode)
        Ls.append(L)
    L = np.mean(Ls, 0); P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return saerens(P, pri) if em else P


# ------------------------------------------------------------------ zero-shot
def zeroshot(F, kind, enc, te, classes):
    f = f"features/text_{kind}_{enc}.npz"
    if not os.path.exists(f):
        return None
    d = np.load(f, allow_pickle=True)
    tc, T = list(d["classes"].astype(str)), d["T"]
    X = F[enc][te]; X = X / np.linalg.norm(X, axis=1, keepdims=True)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    S = 100 * X @ T.T
    P = np.full((len(X), len(classes)), 1e-9)
    for j, c in enumerate(tc):
        if c in classes:
            P[:, classes.index(c)] = np.exp(S[:, j] - S.max(1))
    return P / P.sum(1, keepdims=True)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    kind, var, out = sys.argv[1:4]
    F, y, s, ids = load_feats(kind, var)
    ids = ids if ids is not None and len(ids) == len(y) else None
    encs = sorted(F); classes = sorted(set(y))
    if not NO_TORCH:
        from deep_heads import fit_predict
    Xc = np.hstack([StandardScaler().fit_transform(F[k]) for k in encs])
    res, sens = {}, []
    os.makedirs("results/base_preds", exist_ok=True)
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20 or pd.Series(y[te]).value_counts().min() < TEST_MIN:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))
        P = {}
        for mode in ("erm", "srcnorm", "adabn", "combat", "coral") + (() if NO_TORCH else ("tent",)):
            P[f"{mode}_ens"] = ens(F, encs, tr, te, y, s, classes, mode)
        P["erm+em_ens"] = ens(F, encs, tr, te, y, s, classes, "erm", em=True)
        P["srcnorm+em_ens"] = ens(F, encs, tr, te, y, s, classes, "srcnorm", em=True)
        for m in () if NO_TORCH else ("mlp", "groupdro", "dann"):
            P[f"{m}_concat"] = np.mean([fit_predict(m, Xc[tr], y[tr], s[tr], Xc[te], classes, sd) for sd in (0, 1, 2)], 0)
        for e in encs:
            Z = zeroshot(F, kind, e, te, classes)
            if Z is not None:
                P[f"zeroshot_{e}"] = Z
        res[v] = {k: score(y[te], p, classes) for k, p in P.items()}
        extra = {"pid": np.asarray(ids)[te].astype(str)} if ids is not None else {}
        np.savez_compressed(f"results/base_preds/{kind}_{var}_{v}.npz", y=y[te].astype(str), classes=np.array(classes), **extra, **P)
        print(v, {k: round(r["auc"], 3) for k, r in res[v].items()}, flush=True)

        # ---- sensitivity of SCOPE-v2 to the unlabelled batch (binary sites only for the prevalence curve)
        rng = np.random.default_rng(0)
        idx = np.where(te)[0]
        experts = []
        for e in encs:
            g = StandardScaler().fit(F[e][tr]); Z = g.transform(F[e][tr]); Zn = np.empty_like(Z)
            for u in np.unique(s[tr]):
                Zn[s[tr] == u] = t_std(Z[s[tr] == u])
            clf = LogisticRegression(C=C_REG, max_iter=5000).fit(Zn, y[tr], sample_weight=cell_weights(y[tr], s[tr]))
            experts.append((e, g, clf))

        def predict(rows, stat_rows):
            Ls = []
            for e, g, clf in experts:
                Zs = g.transform(F[e][stat_rows]); Z = g.transform(F[e][rows])
                L = clf.predict_log_proba((Z - Zs.mean(0)) / (Zs.std(0) + EPS))
                o = np.full((len(rows), len(classes)), -50.0); o[:, [classes.index(c) for c in clf.classes_]] = L
                Ls.append(o)
            L = np.mean(Ls, 0); Pp = np.exp(L - L.max(1, keepdims=True)); return Pp / Pp.sum(1, keepdims=True)

        for nt in (5, 10, 25, 50, 100, 200):
            if nt >= len(idx):
                continue
            for r in range(20):
                sub = rng.choice(idx, nt, replace=False)
                sens.append(dict(site=v, kind="n_t", x=nt, rep=r, **score(y[idx], predict(idx, sub), classes)))
        sens.append(dict(site=v, kind="n_t", x=len(idx), rep=0, **score(y[idx], predict(idx, idx), classes)))
        if len(set(y[te])) == 2:
            pos = {"ct": "COVID", "matched": "COVID", "camelyon": "tumor", "isic": "malignant", "fundus": "referable", "smdg": "glaucoma", "cxr": "abnormal"}[kind]
            ip, ineg = idx[y[idx] == pos], idx[y[idx] != pos]
            Perm = P["erm_ens"]                                  # ERM does not depend on the batch; rows follow idx
            for pi in (0.1, 0.25, 0.5, 0.75, 0.9):
                for r in range(20):
                    k = int(round(200 * pi))
                    b = np.r_[rng.choice(ip, k, replace=k > len(ip)), rng.choice(ineg, 200 - k, replace=200 - k > len(ineg))]
                    sens.append(dict(site=v, kind="prev_scope", x=pi, rep=r, **score(y[b], predict(b, b), classes)))
                    sens.append(dict(site=v, kind="prev_erm", x=pi, rep=r, **score(y[b], Perm[np.searchsorted(idx, b)], classes)))
    json.dump(res, open(out + ".json", "w"), indent=1)
    pd.DataFrame(sens).to_csv(out + "_sens.csv", index=False)
    A = pd.DataFrame({v: {k: r["auc"] for k, r in d.items()} for v, d in res.items()}); A["mean"] = A.mean(1)
    B = pd.DataFrame({v: {k: r["bacc"] for k, r in d.items()} for v, d in res.items()}); B["mean"] = B.mean(1)
    print("AUC\n", A.round(3).sort_values("mean").to_string()); print("bAcc\n", B.round(3).sort_values("mean").to_string())
    print("done", flush=True)
