"""Power analysis of the site-level gain (PLAN_decomposition_power.md, E2).

usage (from ~/fragmm): power.py   writes results/power_sites.csv, results/power_curve.csv, results/power_summary.csv
"""
import json
import numpy as np, pandas as pd
from scipy import stats

KINDS = ["ct", "camelyon", "isic", "fundus", "smdg", "cxr"]


def site_gains():
    rows = []
    for k in KINDS:
        d = json.load(open(f"results/rev_{k}.json"))
        for v, r in d.items():
            rows.append(dict(kind=k, site=v, gain=r["scope_rev"]["auc"] - r["erm_rev"]["auc"]))
    return pd.DataFrame(rows)


def n_needed(delta, sd, power=0.8, alpha=0.05):
    if delta <= 0:
        return np.inf
    for n in range(3, 5001):
        nc = delta / sd * np.sqrt(n); t = stats.t.ppf(1 - alpha / 2, n - 1)
        if 1 - stats.nct.cdf(t, n - 1, nc) + stats.nct.cdf(-t, n - 1, nc) >= power:
            return n
    return np.inf


def mde(n, sd, power=0.8, alpha=0.05):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        nc = mid / sd * np.sqrt(n); t = stats.t.ppf(1 - alpha / 2, n - 1)
        p = 1 - stats.nct.cdf(t, n - 1, nc) + stats.nct.cdf(-t, n - 1, nc)
        lo, hi = (mid, hi) if p < power else (lo, mid)
    return hi


def main():
    G = site_gains(); G.to_csv("results/power_sites.csv", index=False)
    g = G.gain.values; sd = g.std(ddof=1)
    summ = [dict(scope=k, n_sites=len(x), mean=x.gain.mean(), median=x.gain.median(),
                 sd=x.gain.std(ddof=1), mde80=mde(len(x), x.gain.std(ddof=1)) if len(x) > 2 else np.nan)
            for k, x in G.groupby("kind")]
    gl = np.delete(g, np.argmax(g))
    summ.append(dict(scope="pooled", n_sites=len(g), mean=g.mean(), median=np.median(g), sd=sd, mde80=mde(len(g), sd),
                     mean_wo_max=gl.mean(), wilcoxon_p=stats.wilcoxon(g).pvalue,
                     n80_mean=n_needed(g.mean(), sd), n80_median=n_needed(np.median(g), sd),
                     n80_wo_max=n_needed(gl.mean(), gl.std(ddof=1))))
    pd.DataFrame(summ).to_csv("results/power_summary.csv", index=False)
    rng = np.random.default_rng(0); curve = []
    for src, x in (("all", g), ("wo_max", gl)):
        for K in (5, 10, 20, 30, 40, 60, 80, 100, 150, 200):
            hit = 0
            for _ in range(2000):
                d = rng.choice(x, K, replace=True)
                hit += (np.any(d != 0) and stats.wilcoxon(d).pvalue < 0.05)
            curve.append(dict(source=src, K=K, power=hit / 2000))
    pd.DataFrame(curve).to_csv("results/power_curve.csv", index=False)
    print(pd.DataFrame(summ).round(4).to_string()); print(pd.DataFrame(curve).to_string())


if __name__ == "__main__":
    main()
