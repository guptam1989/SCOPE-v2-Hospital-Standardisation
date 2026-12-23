"""Real-data test of the effective-sample-size prediction (theory, part d).

Controlled protocol of scope_rev.run_conf, with the number of training cases per class capped at several values.
Prediction: the AUC of the final layer depends on (rho, n) mainly through n_eff = 4 * sum_s n_s pi_s (1 - pi_s).
Unconfounded draws (rho = 0.5) at caps 5..200 give a reference curve AUC(n_eff); confounded draws
(rho in 0.7, 0.9, 0.95 at caps 25..200) are predicted from it by interpolation in log n_eff, and the error is compared
with the naive prediction AUC(rho = 0.5, same n). Same triples (at most 30, seed 0) and estimator as the paper.
usage: neff_real.py <kind> [reps]. Writes results/neff_<kind>.csv.
"""
import itertools, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope_rev import CFG, TEST_MIN, NJ, load, layer
from deconf import score
from theory_sim import neff_of

GRID = [(0.5, c) for c in (5, 10, 25, 50, 100, 200)] + [(r, c) for r in (0.7, 0.9, 0.95) for c in (25, 50, 100, 200)]


def one(F, y, s, A, Bs, Cs, rho, cap, r, pos, neg, classes, E):
    rng = np.random.default_rng(7000 * r + int(rho * 100) * 13 + cap)
    tr = []
    for cls, home, away in ((pos, A, Bs), (neg, Bs, A)):
        ih, ia = np.where((s == home) & (y == cls))[0], np.where((s == away) & (y == cls))[0]
        n = min(len(ih), len(ia), cap); nh = int(round(rho * n))
        tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
    trm = np.zeros(len(y), bool); trm[tr] = True
    te = (s == Cs) & np.isin(y, [pos, neg])
    ne = neff_of(y[trm], s[trm], pos)
    out = []
    for name, mode, wtd in (("erm_rev", "erm", False), ("scope_rev", "srcnorm", True)):
        P, _ = layer(F, E, trm, te, y, s, classes, mode, wtd, True)
        out.append(dict(A=A, B=Bs, C=Cs, rho=rho, cap=cap, rep=r, ntr=int(trm.sum()), neff=ne, method=name,
                        **score(y[te], P, classes)))
    return out


if __name__ == "__main__":
    kind = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    hv, av, encs, pos, neg = CFG[kind]
    F, y, s, _ = load(kind, av, encs); E = encs.split(",")
    keep = np.isin(y, [pos, neg]); F = {k: v[keep] for k, v in F.items()}; y, s = y[keep], s[keep]
    classes = sorted({pos, neg})
    k = max(15, TEST_MIN.get(kind, 0))
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= k and ((s == v) & (y == neg)).sum() >= k]
    trip = list(itertools.permutations(both, 3))
    if len(trip) > 30:
        pick = np.random.default_rng(0).choice(len(trip), 30, replace=False); trip = [trip[i] for i in sorted(pick)]
    jobs = [(A, Bs, C, rho, cap, r) for A, Bs, C in trip for rho, cap in GRID for r in range(reps)]
    out = Parallel(n_jobs=NJ, max_nbytes=None)(delayed(one)(F, y, s, *j, pos, neg, classes, E) for j in jobs)
    df = pd.DataFrame([row for o in out for row in o]); df["data"] = kind
    df.to_csv(f"results/neff_{kind}.csv", index=False)
    print(kind, len(trip), "triples")
    print(df.pivot_table(index=["rho", "cap"], columns="method", values=["auc", "neff"]).round(3).to_string(), flush=True)
