"""Audit v8 (A): leave-one-site-out sensitivity of the mean AUC gain of the final layer (scope_rev - erm_rev).

For every collection and every held-out site v, the mean difference over the remaining sites is re-estimated with
the same cluster bootstrap as stats_rev.py (B = 2000, same resampling units), and the Hartung-Knapp random-effects
estimate is recomputed. Post hoc, reported as sensitivity. Reads results/rev_preds/*.npz.
Writes results/loo_site.csv, tables/rev_loo.tex, tables/numbers_loo.tex (macros \\vl...).
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon, t as tdist

B = 2000
DATA = {"Ct": ("ct", "CT", None), "Cam": ("camelyon", "Histology", "features/camelyon_raw_uni2.npz"),
        "Isic": ("isic", "Dermoscopy", None), "Fund": ("fundus", "Fundus (DR)", None),
        "Smdg": ("smdg", "Glaucoma$^\\dagger$", None), "Cxr": ("cxr", "Chest X-ray$^\\ddagger$", None)}
SITE_NM = {"CCCCII": "CC-CCII", "Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC", "Messidor2": "Messidor-2"}
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
MAC = {}


def mac(name, val):
    name = re.sub(r"[^A-Za-z0-9]", "", name)
    MAC["vl" + "".join(W.get(c, c) for c in name)] = val


def auc(y, P, classes):
    out = []
    for j, c in enumerate(classes):
        t = y == c; n1 = t.sum(); n0 = len(t) - n1
        if 0 < n1 < len(y):
            r = rankdata(P[:, j]); out.append((r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(out))


def groups(gf, site, n):
    if gf and os.path.exists(gf):
        d = np.load(gf, allow_pickle=True)
        g = d["pid"].astype(str)[d["src"].astype(str) == site]
        if len(g) == n:
            return g
    return np.arange(n).astype(str)


def boot_draws(per, rng):
    """Observed per-site deltas and an (B x sites) matrix of bootstrap deltas (nan when a draw has one class)."""
    sites = list(per); obs = {}; M = np.full((B, len(sites)), np.nan)
    for j, v in enumerate(sites):
        y, g, A, E, cl = per[v]; obs[v] = auc(y, A, cl) - auc(y, E, cl)
        ug, inv = np.unique(g, return_inverse=True)
        for b in range(B):
            cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
            idx = np.repeat(np.arange(len(y)), cnt[inv])
            if len(set(y[idx])) < 2:
                continue
            M[b, j] = auc(y[idx], A[idx], cl) - auc(y[idx], E[idx], cl)
    return sites, obs, M


def summ(o, arr):
    arr = np.asarray(arr); arr = arr[~np.isnan(arr)]
    p = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
    return o, np.percentile(arr, 2.5), np.percentile(arr, 97.5), max(min(p, 1.0), 1.0 / B)


def hk(d, v_):
    k = len(d); w = 1 / v_; mu0 = (w * d).sum() / w.sum(); Q = (w * (d - mu0) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v_ + tau2); mu = (ws * d).sum() / ws.sum()
    q = max((ws * (d - mu) ** 2).sum() / (k - 1), 1e-12); se = np.sqrt(q / ws.sum())
    return mu, 2 * tdist.sf(abs(mu / se), k - 1)


def pv(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def pcell(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


rng = np.random.default_rng(1)
rows, trows = [], []
for tag, (kind, disp, gf) in DATA.items():
    per = {}
    for f in sorted(glob.glob(f"results/rev_preds/{kind}_*.npz")):
        v = f[len(f"results/rev_preds/{kind}_"):-4]
        d = np.load(f, allow_pickle=True); y = d["y"].astype(str)
        per[v] = (y, groups(gf, v, len(y)), d["scope_rev"], d["erm_rev"], list(d["classes"].astype(str)))
    if not per:
        print("skip", tag); continue
    sites, obs, M = boot_draws(per, rng)
    var = np.nanvar(M, axis=0)
    full = summ(np.mean(list(obs.values())), np.nanmean(M, axis=1))
    for j, v in enumerate(sites):
        keep = [i for i in range(len(sites)) if i != j]
        dm, lo, hi, p = summ(np.mean([obs[sites[i]] for i in keep]), np.nanmean(M[:, keep], axis=1))
        re_, re_p = hk(np.array([obs[sites[i]] for i in keep]), np.maximum(var[keep], 1e-8))
        rows.append(dict(data=kind, dropped=v, site_delta=obs[v], mean=dm, lo=lo, hi=hi, p=p, re=re_, re_p=re_p))
    R = pd.DataFrame([r for r in rows if r["data"] == kind])
    top = R.loc[R.site_delta.idxmax()]
    worst = R.loc[R.p.idxmax()]
    med = float(np.median(list(obs.values())))
    mac(f"{tag}Med", f"${med:+.3f}$"); mac(f"{tag}TopSite", SITE_NM.get(top.dropped, top.dropped))
    mac(f"{tag}TopDelta", f"${top.site_delta:+.3f}$"); mac(f"{tag}NoTopDelta", f"${top['mean']:+.3f}$")
    mac(f"{tag}NoTopLo", f"${top.lo:+.3f}$"); mac(f"{tag}NoTopHi", f"${top.hi:+.3f}$"); mac(f"{tag}NoTopP", pv(top.p))
    mac(f"{tag}NoTopReDelta", f"${top.re:+.3f}$"); mac(f"{tag}NoTopReP", pv(top.re_p))
    mac(f"{tag}MaxP", pv(worst.p)); mac(f"{tag}MaxPSite", SITE_NM.get(worst.dropped, worst.dropped))
    mac(f"{tag}NDropSig", str(int((R.p < 0.05).sum()))); mac(f"{tag}NSites", str(len(R)))
    trows.append((disp, len(sites), full, med, SITE_NM.get(top.dropped, top.dropped), top, worst, int((R.p < 0.05).sum())))
    print(disp, "full", np.round(full, 4), "median", round(med, 4), "\n", R.round(4).to_string(), flush=True)

pd.DataFrame(rows).to_csv("results/loo_site.csv", index=False)
with open("tables/rev_loo.tex", "w") as f:
    f.write("\\begin{tabular}{lcccclcc}\n\\toprule\n")
    f.write("Data & Sites & Mean $\\Delta$ ($p$) & Median $\\Delta$ & Largest site gain & Mean $\\Delta$ without it [95\\% CI] & $p$ & Drops with $p<0.05$ \\\\\n\\midrule\n")
    for disp, k, full, med, tn, top, worst, ns in trows:
        f.write(f"{disp} & {k} & ${full[0]:+.3f}$ ({pcell(full[3])}) & ${med:+.3f}$ & {tn} (${top.site_delta:+.3f}$) & "
                f"${top['mean']:+.3f}$ [${top.lo:+.3f}$, ${top.hi:+.3f}$] & {pcell(top.p)} & {ns}/{k} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/numbers_loo.tex", "w") as f:
    for k in sorted(MAC):
        f.write(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}\n")
print("macros", len(MAC))
