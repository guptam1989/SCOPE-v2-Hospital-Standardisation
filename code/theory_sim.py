"""Theory check by simulation, using the exact expert/gate code of the final layer (scope_rev.layer).

Model: x = a_s + y*Delta + eps, eps ~ N(0, I_d), hospital offsets a_s = tau * z_s * u (z_s ~ N(0,1)), unit u with
cos^2(angle(u, Delta)) = c. Oracle within-hospital AUC = Phi(delta/sqrt(2)), delta = ||Delta||.
Predictions (population, cell-balanced weights, linear discriminant):
  SCOPE  : w ~ Delta                         -> AUC = Phi(delta / sqrt 2)
  ERM    : w ~ (I + S_a)^{-1} Delta,  S_a = covariance of the training offsets
           -> AUC = Phi( (w.Delta) / (sqrt 2 * ||w||) )
Part A: K = 4 balanced training hospitals, n = 1000 per hospital, tau x c grid; observed vs predicted AUC.
Part B: controlled confounding with two training hospitals (rho, n per class); SCOPE AUC against the effective
        number of contrast-carrying cases n_eff = 4 * sum_s n_s pi_s (1 - pi_s).
Writes results/theory_simA.csv, results/theory_simB.csv.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope_rev import layer, mauc

D, DELTA = 64, np.sqrt(2) * norm.ppf(0.85)          # oracle AUC 0.85
NJ = int(os.environ.get("NCPUS", "1"))
CL = ["neg", "pos"]


def dirs(rng, c):
    e1 = np.zeros(D); e1[0] = 1.0; e2 = np.zeros(D); e2[1] = 1.0
    return DELTA * e1, np.sqrt(c) * e1 + np.sqrt(1 - c) * e2


def site(rng, a, n_pos, n_neg, Delta):
    X = rng.standard_normal((n_pos + n_neg, D)) + a
    X[:n_pos] += Delta
    return X, np.array(["pos"] * n_pos + ["neg"] * n_neg)


def neff_of(y, s, pos="pos"):
    """Effective number of contrast-carrying training cases, 4 * sum_s n_s pi_s (1 - pi_s)."""
    out = 0.0
    for v in np.unique(s):
        m = s == v; p = (y[m] == pos).mean(); out += 4 * m.sum() * p * (1 - p)
    return float(out)


def fit_eval(X, y, s, tr, te):
    F = {"x": X}; out = {}
    for name, mode, gated in (("erm", "erm", True), ("scope", "srcnorm", True), ("ungated", "srcnorm", False)):
        P, _ = layer(F, ["x"], tr, te, y, s, CL, mode, False, gated)
        out[name] = mauc(y[te], P, CL)
    return out


def partA(tau, c, rep, K=4, n=1000):
    rng = np.random.default_rng(10_000 + rep * 97 + int(tau * 10) * 7 + int(c * 100))
    Delta, u = dirs(rng, c)
    A = [tau * rng.standard_normal() * u for _ in range(K + 1)]
    Xs, ys, ss = [], [], []
    for k in range(K + 1):
        X, y = site(rng, A[k], n // 2, n // 2, Delta); Xs.append(X); ys.append(y); ss.append(np.full(len(y), f"h{k}"))
    X, y, s = np.vstack(Xs), np.concatenate(ys), np.concatenate(ss)
    te = s == f"h{K}"; tr = ~te
    obs = fit_eval(X, y, s, tr, te)
    Ar = np.array(A[:K]); Sa = np.cov(Ar.T, bias=True)
    w = np.linalg.solve(np.eye(D) + Sa, Delta)
    pe = norm.cdf((w @ Delta) / (np.sqrt(2) * np.linalg.norm(w)))
    return dict(tau=tau, c=c, rep=rep, erm=obs["erm"], scope=obs["scope"], pred_erm=pe, pred_scope=norm.cdf(DELTA / np.sqrt(2)))


def partB(rho, n, rep, tau=2.0, c=0.3):
    rng = np.random.default_rng(50_000 + rep * 131 + int(rho * 1000) + n)
    Delta, u = dirs(rng, c)
    aA, aB, aC = (tau * rng.standard_normal() * u for _ in range(3))
    nh = int(round(rho * n))
    XA, yA = site(rng, aA, nh, n - nh, Delta)        # hospital A: share rho of the positives, 1 - rho of the negatives
    XB, yB = site(rng, aB, n - nh, nh, Delta)
    XC, yC = site(rng, aC, 500, 500, Delta)
    X = np.vstack([XA, XB, XC]); y = np.concatenate([yA, yB, yC])
    s = np.array(["A"] * len(yA) + ["B"] * len(yB) + ["C"] * len(yC))
    te = s == "C"; tr = ~te
    neff = neff_of(y[tr], s[tr])
    obs = fit_eval(X, y, s, tr, te)
    return dict(rho=rho, n=n, rep=rep, neff=neff, **obs)


if __name__ == "__main__":
    jobsA = [(t, c, r) for t in (0, 0.5, 1, 2, 3, 4) for c in (0, 0.1, 0.3, 0.6) for r in range(10)]
    A = pd.DataFrame(Parallel(n_jobs=NJ)(delayed(partA)(*j) for j in jobsA)); A.to_csv("results/theory_simA.csv", index=False)
    print(A.groupby(["tau", "c"])[["erm", "pred_erm", "scope", "pred_scope"]].mean().round(3).to_string(), flush=True)
    jobsB = [(rho, n, r) for rho in (0.5, 0.7, 0.9, 0.95, 0.99, 1.0) for n in (10, 25, 50, 100, 200, 500, 1000) for r in range(20)]
    Bd = pd.DataFrame(Parallel(n_jobs=NJ)(delayed(partB)(*j) for j in jobsB)); Bd.to_csv("results/theory_simB.csv", index=False)
    print(Bd.groupby(["rho", "n"])[["neff", "erm", "scope", "ungated"]].mean().round(3).to_string(), flush=True)
