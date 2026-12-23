"""SCOPE: Source-Conditioned Probing of foundation Embeddings.

Phase 1 (input harmonisation) happens at feature extraction (extract_harmonised.py).
Phase 2  multi-encoder embedding: per-encoder z-scoring, then concatenation (or a single encoder).
Phase 3  source-conditioned training: each training source is shifted by lambda * its class-balanced
         mean (mean of its class means) and optionally scaled by its own spread, so the classifier
         learns contrasts inside a source. Single-class sources are centred by their plain mean.
         Source x class balanced sample weights.
Phase 4  label-free test-time adaptation: EM jointly estimates the unseen source's class prior and its
         class-balanced offset from its unlabeled cases (prior EM of Saerens et al. + offset update).
Hyperparameters (encoder, lambda, scale, C) are chosen by nested leave-one-source-out over the
training sources only. When no training source holds two classes, SCOPE falls back to lambda = 0.

usage (from ~/fragmm):
  scope.py ct       <raw|roi>     <out.json>   CT LOSO (4 two-class sources) + controlled confounding
  scope.py matched  <raw|roi>     <out.json>   COVID vs non-COVID on LargeCT, CNN held-out sites, saves preds
  scope.py lab      -             <out.json>   blood tests, countries as sources
  scope.py camelyon <raw|stain>   <out.json>   histopathology, hospitals as sources
"""
import itertools, json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deconf
from deconf import load_ct, load_lab, cell_weights, score, fit_predict as base_fit_predict

NJ = int(os.environ.get("NCPUS", "8"))


# ------------------------------------------------------------------ data
def load_feats(kind, variant):
    """Returns (dict enc -> X with aligned rows, y, s, ids)."""
    F, ids = {}, None
    if kind in ("ct", "matched"):
        tag = f"_{variant}"
        for enc in os.environ.get("ENCS", "dinov2,bclip,dom").split(","):
            if not os.path.exists(f"features/largect{tag}_{enc}.npz"):
                continue
            p = f"features/largect{tag}_{enc}.npz" + ("" if kind == "matched" else f",features/ccccii{tag}_{enc}.npz")
            F[enc], y, s = load_ct(p)
        d = np.load(f"features/largect{tag}_{sorted(F)[0]}.npz", allow_pickle=True)
        ids = np.array(sorted({deconf.ct_source(p)[1] for p in d["pid"]}))   # load_ct sorts patients by id
        if kind == "matched":
            y = np.where(y == "COVID", "COVID", "NonCOVID")
            assert len(ids) == len(y)
    elif kind == "lab":
        X, y, s = load_lab("data/ictcf/r5.csv", harm=True)
        F["lab"] = X
    elif kind in ("camelyon", "isic", "fundus", "smdg", "cxr"):
        for enc in os.environ.get("ENCS", "dinov2,bclip,dom").split(","):
            d = np.load(f"features/{kind}_{variant}_{enc}.npz", allow_pickle=True)
            F[enc] = d["X"].astype(np.float32); y, s = d["cls"].astype(str), d["src"].astype(str)
    return F, np.asarray(y), np.asarray(s), ids


def build(F, enc):
    if enc == "concat":
        return np.hstack([StandardScaler().fit_transform(F[k]) for k in sorted(F)])
    return F[enc]


def grids(encs):
    E = list(encs) + (["concat"] if len(encs) > 1 else [])
    # final SCOPE: gate between pooled training (lam = 0) and per-source standardisation (lam = 1, plain
    # moments, identical at training and test time); 'balanced' entries reproduce the first design (ablation)
    full = [dict(enc=e, lam=l, scale=l > 0, C=C, offset="plain") for e in E for l in [0.0, 1.0] for C in [0.01, 0.05, 0.2]]
    full += [dict(enc=e, lam=l, scale=sc, C=C, offset="balanced") for e in E for l in [0.5, 1.0] for sc in [False, True]
             for C in [0.01, 0.05, 0.2]]
    fast = [g for g in full if g["C"] == 0.05]
    return full, fast


# ------------------------------------------------------------------ SCOPE core
def _offset(Z, y, m, mode):
    cls = np.unique(y[m])
    if mode == "balanced" and len(cls) >= 2:
        return np.mean([Z[m & (y == c)].mean(0) for c in cls], 0)
    return Z[m].mean(0)


class SCOPE:
    def __init__(self, lam=1.0, scale=False, C=0.05, em=True, offset="balanced"):
        self.lam, self.scale, self.C, self.em, self.offset = lam, scale, C, em, offset

    def _tf(self, Z, mu, sd):
        Z = Z - self.lam * mu
        return Z / sd if self.scale else Z

    def fit(self, X, y, s):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        Zt = np.empty_like(Z)
        for v in np.unique(s):
            m = s == v
            Zt[m] = self._tf(Z[m], _offset(Z, y, m, self.offset), Z[m].std(0) + 1e-2)
        w = cell_weights(y, s)
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(Zt, y, sample_weight=w)
        self.classes_ = self.clf.classes_
        self.prior_tr = np.array([w[y == c].sum() for c in self.classes_]) / w.sum()
        return self

    def predict_proba(self, X, iters=50):
        """X: unlabeled cases of ONE unseen source."""
        Z = self.sc.transform(X)
        sd = Z.std(0) + 1e-2
        base = self.clf.predict_proba(self._tf(Z, Z.mean(0), sd))
        if not self.em or self.lam == 0:
            return base
        # EM for the class-balanced offset of the unseen source. The class prior is kept balanced on purpose:
        # re-estimating it moves the threshold toward the majority class, which is optimal for accuracy but
        # not for balanced accuracy, and it diverges when the classifier is over-confident.
        mu = Z.mean(0)
        for _ in range(iters):
            cm = [(base[:, j:j + 1] * Z).sum(0) / max(base[:, j].sum(), 1e-6) for j in range(len(self.classes_))]
            new = np.mean(cm, 0)
            base = self.clf.predict_proba(self._tf(Z, new, sd))
            if np.abs(new - mu).max() < 1e-5:
                break
            mu = new
        return base


def auc_macro(y, P, classes):
    a = [roc_auc_score(y == c, P[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a)) if a else np.nan


def _fit_cfg(F, cfg, tr, y, s, em):
    X = build(F, cfg["enc"])
    return SCOPE(lam=cfg["lam"], scale=cfg["scale"], C=cfg["C"], em=em, offset=cfg["offset"]).fit(X[tr], y[tr], s[tr]), X


def inner_score(F, cfg, tr, y, s):
    """Mean AUC over inner leave-one-source-out folds among the training sources with >= 2 classes."""
    out = []
    for v in np.unique(s[tr]):
        va = tr & (s == v)
        itr = tr & (s != v) & np.isin(y, np.unique(y[va]))
        if len(np.unique(y[va])) < 2 or va.sum() < 10 or len(np.unique(y[itr])) < 2:
            continue
        m, X = _fit_cfg(F, cfg, itr, y, s, em=False)
        out.append(auc_macro(y[va], m.predict_proba(X[va]), list(m.classes_)))
    return float(np.mean(out)) if out else np.nan


def fallback(grid):
    fb = [g for g in grid if g["lam"] == 0 and g["C"] == 0.05] or grid
    return next((g for g in fb if g["enc"] == "concat"), fb[0])


def select(F, tr, y, s, grid, restrict, par):
    grid = [g for g in grid if all(g[k] == v for k, v in restrict.items())]
    if par:
        sc = Parallel(n_jobs=NJ)(delayed(inner_score)(F, g, tr, y, s) for g in grid)
    else:
        sc = [inner_score(F, g, tr, y, s) for g in grid]
    if np.all(np.isnan(sc)):
        return fallback(grid), np.nan
    i = int(np.nanargmax(sc))
    return grid[i], float(sc[i])


VARIANTS = {}   # name -> (grid restriction, em); filled in by set_variants()


def set_variants(encs):
    main = "concat" if len(encs) > 1 else encs[0]
    VARIANTS.clear()
    VARIANTS["scope"] = ({"enc": main, "gate": "ident"}, False)                     # final method
    if os.environ.get("SEL"):                                                       # extension run (SCOPE-S)
        VARIANTS["scope_sel"] = ({"gate": "ident_sel"}, False)                      # nested encoder selection
        if os.environ.get("SEL") == "only":                                         # only scope and scope_sel
            return
    VARIANTS["scope_valgate"] = ({"enc": main, "offset": "plain"}, False)          # gate chosen by nested validation
    VARIANTS["scope_nogate"] = ({"enc": main, "offset": "plain", "lam": 1.0}, False)   # always standardise
    VARIANTS["scope_noSC"] = ({"enc": main, "offset": "plain", "lam": 0.0}, False)     # without phase 3/4
    VARIANTS["scope_v1"] = ({"enc": main}, True)                                   # first design (balanced offset + EM)
    if len(encs) > 1:
        for e in encs:                                                             # without phase 2
            VARIANTS[f"scope_{e}"] = ({"enc": e, "offset": "plain"}, False)


def _pad(P, mcls, classes):
    out = np.zeros((len(P), len(classes)))
    for j, c in enumerate(mcls):
        out[:, classes.index(c)] = P[:, j]
    return out


GATE_M = int(os.environ.get("GATE_M", "5"))          # gate threshold m (default 5; sensitivity runs override)
SCOPE_C = float(os.environ.get("SCOPE_C", "0.05"))   # inverse L2 strength of SCOPE (default 0.05; sensitivity runs)


def identifiable(y, s, m=None):
    """Identifiability gate: per-source standardisation is used only if at least one training source holds
    >= m cases of each of at least two classes, i.e. a within-source class contrast exists."""
    m = GATE_M if m is None else m
    for v in np.unique(s):
        c = pd.Series(y[s == v]).value_counts()
        if (c >= m).sum() >= 2:
            return True
    return False


def run_variants(F, tr, te, y, s, classes, grid, names, par, variants=None):
    V = variants if variants is not None else VARIANTS
    preds, cfgs, cache = {}, {}, {}
    for name in names:
        restrict, em = V[name]
        if "enc" in restrict and restrict["enc"] not in F and restrict["enc"] != "concat":
            continue
        key = tuple(sorted(restrict.items()))
        if restrict.get("gate") == "ident":
            ok = identifiable(y[tr], s[tr])
            cache[key] = (dict(enc=restrict["enc"], lam=1.0 if ok else 0.0, scale=ok, C=SCOPE_C, offset="plain"), float(ok))
        if restrict.get("gate") == "ident_sel" and key not in cache:
            # SCOPE-S: gate as in SCOPE, encoder chosen by nested leave-one-training-source-out AUC
            ok = identifiable(y[tr], s[tr])
            E = sorted(F) + (["concat"] if len(F) > 1 else [])
            cand = [dict(enc=e, lam=1.0 if ok else 0.0, scale=ok, C=SCOPE_C, offset="plain") for e in E]
            cfg, isc = select(F, tr, y, s, cand, {}, par)
            if np.isnan(isc):                     # no inner source holds two classes: keep the default encoder
                cfg = dict(cand[-1])
            cache[key] = (cfg, isc)
        if key not in cache:
            cache[key] = select(F, tr, y, s, grid, restrict, par)
        cfg, isc = cache[key]
        m, X = _fit_cfg(F, cfg, tr, y, s, em=em)
        preds[name] = _pad(m.predict_proba(X[te]), m.classes_, classes)
        cfgs[name] = dict(cfg, inner_auc=isc)
    return preds, cfgs


def baselines(F, tr, te, y, s, classes, enc, which=("erm", "rw", "erase", "wisce", "srcnorm")):
    X = build(F, enc)
    out = {}
    for b in which:
        if b == "srcnorm":   # naive per-source standardisation (plain means, AdaBN / ComBat-like), no EM
            m = SCOPE(lam=1.0, scale=True, C=0.05, em=False, offset="plain").fit(X[tr], y[tr], s[tr])
            out[f"srcnorm_{enc}"] = _pad(m.predict_proba(X[te]), m.classes_, classes)
        else:
            out[f"{b}_{enc}"] = base_fit_predict(b, X[tr], y[tr], s[tr], X[te], classes)
    return out


# ------------------------------------------------------------------ protocols
def loso(F, y, s, grid, encs, ids=None, tag=""):
    classes = sorted(set(y))
    res = {}
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))
        preds = {}
        if not os.environ.get("NOBASE"):     # sensitivity runs need only the SCOPE variants
            for e in list(encs) + (["concat"] if len(encs) > 1 else []):
                preds.update(baselines(F, tr, te, y, s, classes, e))
        p2, cfgs = run_variants(F, tr, te, y, s, classes, grid, list(VARIANTS), par=True)
        preds.update(p2)
        res[v] = {k: score(y[te], P, classes) for k, P in preds.items()}
        res[v]["_cfg"] = cfgs
        if os.environ.get("SAVEPREDS"):        # per-hospital predictions for paired bootstrap tests
            os.makedirs("results/lpreds", exist_ok=True)
            np.savez_compressed(f"results/lpreds/{os.environ['SAVEPREDS']}_{v}.npz", y=np.asarray(y[te]).astype(str),
                                classes=np.array(classes), **{k: P for k, P in preds.items()})
        if ids is not None:
            pos = classes.index("COVID")
            for k, P in preds.items():
                pd.DataFrame({"y": (y[te] == "COVID").astype(int), "p": P[:, pos]}, index=ids[te]) \
                  .to_csv(f"results/preds/{k}{tag}_loso_{v}_s0.csv")
        print("LOSO", v, {k: (round(r["auc"], 3), round(r["bacc"], 3)) for k, r in res[v].items() if k[0] != "_"},
              cfgs.get("scope"), flush=True)
    return res


def _conf_one(F, y, s, A, B, C, rho, r, pos, neg, classes, encs, grid, variants):
    rng = np.random.default_rng(1000 * r + int(rho * 100))
    tr = []
    for cls, home, away in ((pos, A, B), (neg, B, A)):
        ih, ia = np.where((s == home) & (y == cls))[0], np.where((s == away) & (y == cls))[0]
        n = min(len(ih), len(ia), 200)
        nh = int(round(rho * n))
        tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
    trm = np.zeros(len(y), bool); trm[tr] = True
    te = (s == C) & np.isin(y, [pos, neg])
    preds = {}
    for e in ([] if os.environ.get("NOBASE") else list(encs) + (["concat"] if len(encs) > 1 else [])):
        preds.update(baselines(F, trm, te, y, s, classes, e, which=("erm", "rw", "wisce", "srcnorm")))
    p2, cfgs = run_variants(F, trm, te, y, s, classes, grid, list(variants), par=False, variants=variants)
    preds.update(p2)
    rows = [dict(A=A, B=B, C=C, rho=rho, rep=r, method=k, **score(y[te], P, classes)) for k, P in preds.items()]
    rows.append(dict(A=A, B=B, C=C, rho=rho, rep=r, method="_cfg", cfg=json.dumps(cfgs["scope"])))
    return rows


def confounded(F, y, s, pos, neg, encs, grid, rhos=(0.5, 0.7, 0.9, 0.95, 1.0), reps=5):
    keep = np.isin(y, [pos, neg]); F = {k: v[keep] for k, v in F.items()}; y, s = y[keep], s[keep]
    classes = sorted({pos, neg})
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= 15 and ((s == v) & (y == neg)).sum() >= 15]
    print("confounding sources:", both, flush=True)
    jobs = [(A, B, C, rho, r) for A, B, C in itertools.permutations(both, 3) for rho in rhos for r in range(reps)]
    out = Parallel(n_jobs=NJ)(delayed(_conf_one)(F, y, s, *j, pos, neg, classes, encs, grid, dict(VARIANTS)) for j in jobs)
    return pd.DataFrame([row for o in out for row in o])


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    kind, VAR, out = sys.argv[1:4]
    F, y, s, ids = load_feats(kind, VAR)
    encs = tuple(sorted(F))
    GRID, GRID_FAST = grids(encs)
    if kind == "lab":
        GRID = [dict(g, enc="lab") for g in GRID if g["enc"] == "lab"]
        GRID_FAST = [dict(g, enc="lab") for g in GRID_FAST if g["enc"] == "lab"]
    set_variants(list(encs))
    print(kind, VAR, {k: v.shape for k, v in F.items()}); print(pd.crosstab(s, y), flush=True)
    os.makedirs("results/preds", exist_ok=True)
    if not (len(sys.argv) > 4 and sys.argv[4] == "confonly"):   # confonly: LOSO json already written, rerun confounding
        res = {"loso": loso(F, y, s, GRID, encs, ids=ids if kind == "matched" else None, tag=f"_{VAR}")}
        json.dump(res, open(out, "w"), indent=1, default=str)
    if kind != "matched" and not (len(sys.argv) > 4 and sys.argv[4] == "losoonly"):
        pos, neg = {"ct": ("COVID", "Normal"), "lab": ("COVID", "Normal"), "camelyon": ("tumor", "normal")}[kind]
        df = confounded(F, y, s, pos, neg, encs, GRID_FAST)
        df.to_csv(out.replace(".json", "_conf.csv"), index=False)
        d = df[df.method != "_cfg"]
        print(d.pivot_table(index="rho", columns="method", values="auc", aggfunc="mean").round(3).T.to_string())
        print(d.pivot_table(index="rho", columns="method", values="bacc", aggfunc="mean").round(3).T.to_string())
    print("done", flush=True)
