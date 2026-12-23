"""Deep domain-generalisation heads on the FINAL SCOPE features (Phase 1 input, three-encoder embedding),
with exactly the folds and confounding draws used for SCOPE, so that they are directly comparable.
Heads (from deep_heads.py): mlp (ERM), groupdro (groups = hospital x class), dann (gradient-reversal hospital
adversary), cdann (class-conditional adversary). Three seeds; in the confounding protocol seed r also fixes
the training draw, with the same sampler and random state as scope.py (reps 0-2 of SCOPE's 0-4).
Writes results/deep_final_<kind>_<var>.csv and per-hospital seed-averaged predictions in results/lpreds/.
usage: deep_final.py   (run from ~/fragmm, GPU)"""
import itertools, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from scope import load_feats, build
from deep_heads import fit_predict
from deconf import score

METHODS = ["mlp", "groupdro", "dann", "cdann"]
SEEDS = (0, 1, 2)
os.makedirs("results/lpreds", exist_ok=True)

for kind, var, pos, neg in [("ct", "roi", "COVID", "Normal"), ("camelyon", "stain", "tumor", "normal")]:
    F, y, s, _ = load_feats(kind, var)
    X = build(F, "concat")
    classes = sorted(set(y)); rows = []
    for v in np.unique(s):                                    # leave-one-source-out, as scope.loso
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))
        avg = {}
        for m in METHODS:
            Ps = [fit_predict(m, X[tr], y[tr], s[tr], X[te], classes, sd) for sd in SEEDS]
            for sd, P in zip(SEEDS, Ps):
                rows.append(dict(protocol="loso", C=v, method=m, seed=sd, **score(y[te], P, classes)))
            avg[f"deep_{m}"] = np.mean(Ps, 0)
        np.savez_compressed(f"results/lpreds/deep_{kind}_{var}_{v}.npz", y=np.asarray(y[te]).astype(str),
                            classes=np.array(classes), **avg)
        print(kind, "LOSO", v, {r["method"]: round(r["auc"], 3) for r in rows if r["C"] == v and r["seed"] == 0}, flush=True)
    keep = np.isin(y, [pos, neg]); Xk, yk, sk = X[keep], y[keep], s[keep]      # as scope.confounded
    ck = sorted({pos, neg})
    both = [v for v in np.unique(sk) if ((sk == v) & (yk == pos)).sum() >= 15 and ((sk == v) & (yk == neg)).sum() >= 15]
    for A, B, C in itertools.permutations(both, 3):
        for rho in (0.5, 0.9, 0.95, 1.0):
            for r in SEEDS:
                rng = np.random.default_rng(1000 * r + int(rho * 100)); tr = []
                for cls, home, away in ((pos, A, B), (neg, B, A)):
                    ih, ia = np.where((sk == home) & (yk == cls))[0], np.where((sk == away) & (yk == cls))[0]
                    n = min(len(ih), len(ia), 200); nh = int(round(rho * n))
                    tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
                tr = np.array(tr); te = np.where((sk == C) & np.isin(yk, [pos, neg]))[0]
                for m in METHODS:
                    P = fit_predict(m, Xk[tr], yk[tr], sk[tr], Xk[te], ck, r)
                    rows.append(dict(protocol="conf", A=A, B=B, C=C, rho=rho, rep=r, method=m, **score(yk[te], P, ck)))
        print(kind, "conf triple done", A, B, C, flush=True)
    df = pd.DataFrame(rows); df.to_csv(f"results/deep_final_{kind}_{var}.csv", index=False)
    print(df[df.protocol == "loso"].pivot_table(index="C", columns="method", values="auc").round(3))
    print(df[df.protocol == "conf"].pivot_table(index="rho", columns="method", values=["auc", "bacc"]).round(3))
print("done")
