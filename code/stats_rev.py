"""Statistics, tables and macros for the revised SCOPE layer (DESIGN_scope_revision.md, PREREG_glaucoma.md).
Reads results/rev_preds/*.npz, results/rev_<kind>_conf.csv, results/rev_<kind>_sens.csv, results/base_preds/*.npz.
Writes tables/rev_loso.tex, tables/rev_ablation.tex, tables/rev_conf.tex, tables/rev_base.tex, tables/numbers_rev.tex
(macros \\vr...), results/rev_summary.csv."""
import glob, os, re
import numpy as np, pandas as pd
import json, itertools
from scipy.stats import wilcoxon, t as tdist
from sklearn.metrics import balanced_accuracy_score

B = 2000
MAC = {}
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def mac(name, val):
    name = re.sub(r"[^A-Za-z0-9]", "", name)
    MAC["vr" + "".join(W.get(c, c) for c in name)] = val


def _auc1(t, x):
    from scipy.stats import rankdata
    r = rankdata(x); n1 = t.sum(); n0 = len(t) - n1
    return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, P, classes):
    a = [_auc1(y == c, P[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a))


def bacc(y, P, classes):
    return float(balanced_accuracy_score(y, np.array(classes)[P.argmax(1)]))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out


def f3(x):
    return f"{x:.3f}"


def sg(x):
    return f"${x:+.3f}$"


def pv(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def pcell(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


DATA = {  # tag: (kind, display, base_preds prefix, groups file)
    "Ct": ("ct", "CT", "ct_roi", None),
    "Cam": ("camelyon", "Histology", "camelyon_raw", "features/camelyon_raw_uni2.npz"),
    "Isic": ("isic", "Dermoscopy", "isic_raw", None),
    "Fund": ("fundus", "Fundus (DR)", "fundus_raw", None),
    "Smdg": ("smdg", "Glaucoma$^\\dagger$", "smdg_raw", None),
    "Cxr": ("cxr", "Chest X-ray$^\\ddagger$", "cxr_raw", None),
}
SITE_NM = {"CCCCII": "CC-CCII", "Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC", "Messidor2": "Messidor-2"}


def groups_for(tag, site, n):
    gf = DATA[tag][3]
    if gf and os.path.exists(gf):
        d = np.load(gf, allow_pickle=True)
        g = d["pid"].astype(str)[d["src"].astype(str) == site]
        if len(g) == n:
            return g
    return np.arange(n).astype(str)


def boot(per, a, b, rng, metric=auc):
    """per: {site: (y, g, P, classes)}; returns per-site and mean deltas with cluster bootstrap CIs and p-values."""
    sites = list(per)
    obs = {v: metric(per[v][0], per[v][2][a], per[v][3]) - metric(per[v][0], per[v][2][b], per[v][3]) for v in sites}
    bs = {v: [] for v in sites}; bm = []
    idxs = {v: (np.unique(per[v][1], return_inverse=True)) for v in sites}
    for _ in range(B):
        d = []
        for v in sites:
            y, g, P, cl = per[v]; ug, inv = idxs[v]
            pick = rng.integers(0, len(ug), len(ug))
            cnt = np.bincount(pick, minlength=len(ug))
            idx = np.repeat(np.arange(len(y)), cnt[inv])
            if len(set(y[idx])) < 2:
                continue
            x = metric(y[idx], P[a][idx], cl) - metric(y[idx], P[b][idx], cl)
            bs[v].append(x); d.append(x)
        bm.append(np.mean(d))

    def summ(o, arr):
        arr = np.asarray(arr); p = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
        return dict(delta=o, lo=np.percentile(arr, 2.5), hi=np.percentile(arr, 97.5), p=max(min(p, 1.0), 1.0 / B), var=float(np.var(arr)))
    out = {v: summ(obs[v], bs[v]) for v in sites}
    out["mean"] = summ(np.mean(list(obs.values())), bm)
    return out


def site_level(R, sites):
    """Inference that treats sites as a sample: Wilcoxon over sites and Hartung-Knapp random-effects pooling
    of the per-site differences, with the per-site variances taken from the cluster bootstrap."""
    d = np.array([R[v]["delta"] for v in sites]); v_ = np.array([max(R[v]["var"], 1e-8) for v in sites]); k = len(d)
    try:
        wp = wilcoxon(d).pvalue
    except ValueError:
        wp = 1.0
    w = 1 / v_; mu0 = (w * d).sum() / w.sum(); Q = (w * (d - mu0) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (v_ + tau2); mu = (ws * d).sum() / ws.sum()
    q = max((ws * (d - mu) ** 2).sum() / (k - 1), 1e-12); se = np.sqrt(q / ws.sum())
    tc = tdist.ppf(0.975, k - 1); p = 2 * tdist.sf(abs(mu / se), k - 1)
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return dict(wil_p=wp, re=mu, re_lo=mu - tc * se, re_hi=mu + tc * se, re_p=p, tau=np.sqrt(tau2), I2=I2, npos=int((d > 0).sum()), k=k)


def calib_bacc(y, L, cl, k, draws, rng):
    """Balanced accuracy after a per-class log-offset fitted on k labelled cases per class of the new site
    (grid search, ties broken towards the smallest offset), evaluated on the remaining cases of that site."""
    present = [c for c in cl if (y == c).sum() > k]
    ci = [cl.index(c) for c in present]
    Lp = L[:, ci]; grid1 = np.round(np.arange(-6, 6.001, 0.25), 2)
    grid = [np.r_[0.0, g] for g in itertools.product(grid1, repeat=len(ci) - 1)]
    grid.sort(key=lambda g: np.abs(g).sum())
    out = []
    for _ in range(draws):
        lab = np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in present])
        rest = np.setdiff1d(np.where(np.isin(y, present))[0], lab)
        best, bb = -1, None
        for g in grid:
            sc = balanced_accuracy_score(y[lab], np.array(present)[(Lp[lab] + g).argmax(1)])
            if sc > best + 1e-12:
                best, bb = sc, g
        out.append(balanced_accuracy_score(y[rest], np.array(present)[(Lp[rest] + bb).argmax(1)]))
    return float(np.mean(out))


rng = np.random.default_rng(1)
calib_rows = []
loso_rows, abl_rows, base_rows, summary = [], [], [], []
METH = ["erm_v2in", "scope_v2", "scope_v2in_w", "erm_rev", "erm_rev_w", "scope_rev_eq", "scope_rev"]
for tag, (kind, disp, bpref, _) in DATA.items():
    files = sorted(glob.glob(f"results/rev_preds/{kind}_*.npz"))
    if not files:
        print("skip", tag); continue
    per = {}
    for f in files:
        v = f[len(f"results/rev_preds/{kind}_"):-4]
        d = np.load(f, allow_pickle=True); y = d["y"].astype(str); cl = list(d["classes"].astype(str))
        P = {m: d[m] for m in METH}
        bf = f"results/base_preds/{bpref}_{v}.npz"
        if os.path.exists(bf):
            db = np.load(bf, allow_pickle=True)
            assert (db["y"].astype(str) == y).all(), f"row mismatch {bf}"
            for k in db.files:
                if k not in ("y", "classes", "pid") and k not in ("erm_ens", "srcnorm_ens"):
                    P["base:" + k] = db[k]
        per[v] = (y, groups_for(tag, v, len(y)), P, cl)
    # ---- main comparison: revised layer vs ERM on the same input and experts
    R = boot(per, "scope_rev", "erm_rev", rng)
    hp = holm([R[v]["p"] for v in per])
    for i, v in enumerate(per):
        y, g, P, cl = per[v]
        loso_rows.append((disp, SITE_NM.get(v, v), auc(y, P["erm_rev"], cl), auc(y, P["scope_rev"], cl), R[v], hp[i],
                          bacc(y, P["erm_rev"], cl), bacc(y, P["scope_rev"], cl)))
    mE = np.mean([auc(*per[v][:1], per[v][2]["erm_rev"], per[v][3]) for v in per])
    mS = np.mean([auc(per[v][0], per[v][2]["scope_rev"], per[v][3]) for v in per])
    bE = np.mean([bacc(per[v][0], per[v][2]["erm_rev"], per[v][3]) for v in per])
    bS = np.mean([bacc(per[v][0], per[v][2]["scope_rev"], per[v][3]) for v in per])
    Rb = boot(per, "scope_rev", "erm_rev", rng, metric=bacc)
    loso_rows.append((disp, "Mean", mE, mS, R["mean"], R["mean"]["p"], bE, bS))
    mac(f"{tag}ErmAuc", f3(mE)); mac(f"{tag}ScopeAuc", f3(mS)); mac(f"{tag}ErmBacc", f3(bE)); mac(f"{tag}ScopeBacc", f3(bS))
    mac(f"{tag}Delta", sg(R["mean"]["delta"])); mac(f"{tag}Lo", sg(R["mean"]["lo"])); mac(f"{tag}Hi", sg(R["mean"]["hi"])); mac(f"{tag}P", pv(R["mean"]["p"]))
    mac(f"{tag}BaccDelta", sg(Rb["mean"]["delta"])); mac(f"{tag}BaccP", pv(Rb["mean"]["p"]))
    mac(f"{tag}NSites", str(len(per)))
    mac(f"{tag}NBetter", str(sum(1 for i, v in enumerate(per) if hp[i] < 0.05 and R[v]["delta"] > 0)))
    mac(f"{tag}NWorse", str(sum(1 for i, v in enumerate(per) if hp[i] < 0.05 and R[v]["delta"] < 0)))
    mac(f"{tag}NBaccBetter", str(sum(1 for v in per if bacc(per[v][0], per[v][2]["scope_rev"], per[v][3]) > bacc(per[v][0], per[v][2]["erm_rev"], per[v][3]))))
    SL = site_level(R, list(per))
    mac(f"{tag}WilP", pv(SL["wil_p"])); mac(f"{tag}NPos", str(SL["npos"]))
    mac(f"{tag}ReDelta", sg(SL["re"])); mac(f"{tag}ReLo", sg(SL["re_lo"])); mac(f"{tag}ReHi", sg(SL["re_hi"])); mac(f"{tag}ReP", pv(SL["re_p"]))
    mac(f"{tag}ReTau", f3(SL["tau"])); mac(f"{tag}ReIsq", f"{100 * SL['I2']:.0f}")
    crng = np.random.default_rng(7)
    for kk in (5, 10):
        cs, ce = [], []
        for v in per:
            y_, g_, P_, cl_ = per[v]
            if min((y_ == c).sum() for c in set(y_)) <= kk:
                continue
            cs.append(calib_bacc(y_, np.log(P_["scope_rev"] + 1e-12), cl_, kk, 50, crng))
            ce.append(calib_bacc(y_, np.log(P_["erm_rev"] + 1e-12), cl_, kk, 50, crng))
            calib_rows.append(dict(data=tag, site=v, k=kk, scope=cs[-1], erm=ce[-1]))
        if cs:
            mac(f"{tag}CalScope{kk}", f3(np.mean(cs))); mac(f"{tag}CalErm{kk}", f3(np.mean(ce)))
            mac(f"{tag}CalNSites{kk}", str(len(cs))); mac(f"{tag}CalNBetter{kk}", str(int(sum(a > b for a, b in zip(cs, ce)))))
    summary.append(dict(data=tag, erm=mE, scope=mS, **{f"d_{k}": x for k, x in R["mean"].items()}, erm_bacc=bE, scope_bacc=bS,
                        **{f"sl_{k}": x for k, x in SL.items()}))
    # ---- ablation against the SCOPE-v2 configuration and the isolated contribution of standardisation
    for a, b, nm in (("scope_rev", "scope_v2", "V"), ("scope_rev", "erm_rev_w", "W"), ("scope_rev_eq", "scope_v2", "In"), ("scope_v2in_w", "scope_v2", "Wt")):
        Rx = boot(per, a, b, rng)["mean"]
        mac(f"{tag}{nm}Delta", sg(Rx["delta"])); mac(f"{tag}{nm}Lo", sg(Rx["lo"])); mac(f"{tag}{nm}Hi", sg(Rx["hi"])); mac(f"{tag}{nm}P", pv(Rx["p"]))
        summary.append(dict(data=tag, cmp=f"{a}-{b}", **Rx))
    means = {m: np.mean([auc(per[v][0], per[v][2][m], per[v][3]) for v in per]) for m in METH}
    for m, x in means.items():
        mac(f"{tag}{m}Auc", f3(x))
    abl_rows.append((disp, means))
    # ---- established baselines on the revised input
    bkeys = sorted({k for v in per for k in per[v][2] if k.startswith("base:")})
    bkeys = [k for k in bkeys if all(k in per[v][2] for v in per)]
    if bkeys:
        res = {}
        ps = []
        for k in bkeys:
            Rk = boot(per, "scope_rev", k, rng)["mean"]; res[k] = Rk; ps.append(Rk["p"])
        hpk = holm(ps)
        nb = 0
        for k, h in zip(bkeys, hpk):
            ma = np.mean([auc(per[v][0], per[v][2][k], per[v][3]) for v in per])
            mb = np.mean([bacc(per[v][0], per[v][2][k], per[v][3]) for v in per])
            base_rows.append((tag, k[5:], ma, mb, res[k]["delta"], h))
            nb += int(h < 0.05 and res[k]["delta"] > 0)
            mac(f"{tag}Base{k[5:]}Auc", f3(ma))
        nb += int(R["mean"]["p"] < 0.05 and R["mean"]["delta"] > 0)                       # ERM counts as an alternative
        mac(f"{tag}BaseNBetter", str(nb)); mac(f"{tag}BaseNComp", str(len(bkeys) + 1))
        mac(f"{tag}BaseNWorse", str(sum(int(h < 0.05 and res[k]["delta"] < 0) for k, h in zip(bkeys, hpk))))
        base_rows.append((tag, "_scope", mS, bS, 0, 1)); base_rows.append((tag, "_erm", mE, bE, R["mean"]["delta"], R["mean"]["p"]))

pd.DataFrame(summary).to_csv("results/rev_summary.csv", index=False)
pd.DataFrame(calib_rows).to_csv("results/rev_calib.csv", index=False)
if os.path.exists("results/rev_smdg_odir.json"):
    od = json.load(open("results/rev_smdg_odir.json"))
    for key, nm in (("scope_rev-erm_rev", ""), ("scope_rev-erm_rev_w", "W")):
        q = od[key]
        mac(f"Odir{nm}Delta", sg(q["delta"])); mac(f"Odir{nm}Lo", sg(q["lo"])); mac(f"Odir{nm}Hi", sg(q["hi"])); mac(f"Odir{nm}P", pv(q["p"]))
        mac(f"Odir{nm}WilP", pv(q["wilcoxon_p"])); mac(f"Odir{nm}NPos", str(q["n_pos"]))
        mac(f"Odir{nm}ScopeAuc", f3(q["mean_a"])); mac(f"Odir{nm}ErmAuc", f3(q["mean_b"]))
    mac("OdirNSites", str(od["n_sites"]))

# ---------------- LOSO table
with open("tables/rev_loso.tex", "w") as f:
    f.write("\\begin{tabular}{llcccccc}\n\\toprule\nData & Held-out site & ERM & SCOPE & $\\Delta$ [95\\% CI] & $p$ & bAcc ERM & bAcc SCOPE \\\\\n\\midrule\n")
    last = None
    for disp, site, e, s_, R, p, be, bs_ in loso_rows:
        if last is not None and disp != last:
            f.write("\\midrule\n")
        last = disp
        b = (lambda x: f"\\textbf{{{x}}}") if site == "Mean" else (lambda x: x)
        f.write(f"{disp if site != 'Mean' else ''} & {b(site)} & {f3(e)} & {f3(s_)} & {sg(R['delta'])} [{R['lo']:+.3f}, {R['hi']:+.3f}] & {pcell(p)} & {f3(be)} & {f3(bs_)} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- ablation table
with open("tables/rev_ablation.tex", "w") as f:
    f.write("\\begin{tabular}{lccccc}\n\\toprule\n & \\multicolumn{2}{c}{Colour normalisation} & \\multicolumn{3}{c}{Artefact-only Phase~1} \\\\\n")
    f.write("\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\nData & equal & weighted & ERM & equal & weighted (SCOPE) \\\\\n\\midrule\n")
    for disp, m in abl_rows:
        f.write(f"{disp} & {f3(m['scope_v2'])} & {f3(m['scope_v2in_w'])} & {f3(m['erm_rev'])} & {f3(m['scope_rev_eq'])} & {f3(m['scope_rev'])} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- confounding table
cr = []
for tag, (kind, disp, _, _) in DATA.items():
    fc = f"results/rev_{kind}_conf.csv"
    if not os.path.exists(fc):
        continue
    df = pd.read_csv(fc)
    tri = df.groupby(["A", "B", "C", "rho", "method"])[["auc", "bacc"]].mean().reset_index()
    for rho in sorted(tri.rho.unique()):
        t = tri[tri.rho == rho].pivot_table(index=["A", "B", "C"], columns="method", values=["auc", "bacc"])
        for k in ("auc", "bacc"):
            try:
                p = wilcoxon(t[(k, "scope_rev")], t[(k, "erm_rev")]).pvalue
            except ValueError:
                p = 1.0
            r = str(int(round(rho * 100)))
            mac(f"Conf{tag}{k}R{r}P", pv(p)); mac(f"Conf{tag}{k}R{r}N", str(len(t)))
            wins = (t[(k, "scope_rev")].groupby(level="C").mean() > t[(k, "erm_rev")].groupby(level="C").mean())
            mac(f"Conf{tag}{k}R{r}WinsC", str(int(wins.sum()))); mac(f"Conf{tag}{k}R{r}NC", str(len(wins)))
        for m in ("erm_rev", "srcnorm_rev_ungated", "scope_rev"):
            a, b = t[("auc", m)].mean(), t[("bacc", m)].mean()
            mac(f"Conf{tag}{m}R{int(round(rho * 100))}Auc", f3(a)); mac(f"Conf{tag}{m}R{int(round(rho * 100))}Bacc", f3(b))
            cr.append((disp, rho, m, a, b))
C = pd.DataFrame(cr, columns=["data", "rho", "method", "auc", "bacc"]); C.to_csv("results/rev_conf_summary.csv", index=False)
with open("tables/rev_conf.tex", "w") as f:
    rhos = sorted(C.rho.unique()) if len(C) else []
    f.write("\\begin{tabular}{ll" + "c" * len(rhos) + "}\n\\toprule\nData & Method & " + " & ".join(f"$\\rho={r:g}$" for r in rhos) + " \\\\\n\\midrule\n")
    NMC = {"erm_rev": "ERM", "srcnorm_rev_ungated": "Ungated std.", "scope_rev": "SCOPE"}
    for i, disp in enumerate(C.data.unique() if len(C) else []):
        if i:
            f.write("\\midrule\n")
        for m in ("erm_rev", "srcnorm_rev_ungated", "scope_rev"):
            cells = []
            for r in rhos:
                q = C[(C.data == disp) & (C.rho == r) & (C.method == m)]
                cells.append(f"{q.auc.iloc[0]:.3f} / {q.bacc.iloc[0]:.3f}" if len(q) else "--")
            f.write(f"{disp if m == 'erm_rev' else ''} & {NMC[m]} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- baselines table
NM = {"_scope": "SCOPE (proposed)", "_erm": "ERM (same experts)", "adabn_ens": "AdaBN", "combat_ens": "ComBat", "coral_ens": "CORAL",
      "tent_ens": "TENT", "erm+em_ens": "ERM + EM prior correction", "srcnorm+em_ens": "Per-site std. + EM prior correction",
      "mlp_concat": "MLP head", "groupdro_concat": "GroupDRO head", "dann_concat": "DANN head",
      "zeroshot_medsiglip": "Zero-shot MedSigLIP", "zeroshot_bclip": "Zero-shot BiomedCLIP"}
BD = pd.DataFrame(base_rows, columns=["tag", "m", "auc", "bacc", "delta", "p"])
BD.to_csv("results/rev_base.csv", index=False)
if len(BD):
    tags = [t for t in DATA if t in set(BD.tag)]
    with open("tables/rev_base.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(tags) + "}\n\\toprule\nMethod & " + " & ".join(DATA[t][1] for t in tags) + " \\\\\n\\midrule\n")
        for m in NM:
            if m not in set(BD.m):
                continue
            cells = []
            for t in tags:
                q = BD[(BD.tag == t) & (BD.m == m)]
                if not len(q):
                    cells.append("--"); continue
                q = q.iloc[0]
                arrow = "" if m == "_scope" or q.p >= 0.05 else ("$^{\\downarrow}$" if q.delta > 0 else "$^{\\uparrow}$")
                a3 = f"{q.auc:.3f}"
                if a3 == f"{BD[BD.tag == t].auc.max():.3f}":
                    a3 = f"\\textbf{{{a3}}}"
                cells.append(f"{a3}{arrow} / {q.bacc:.3f}")
            f.write(f"{NM[m]} & " + " & ".join(cells) + " \\\\\n")
            if m in ("_scope", "srcnorm+em_ens", "dann_concat"):
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- sensitivity macros
for tag, (kind, disp, _, _) in DATA.items():
    fs = f"results/rev_{kind}_sens.csv"
    if not os.path.exists(fs):
        continue
    S = pd.read_csv(fs)
    nt = S[S.kind == "n_t"]
    full = nt.groupby("site").apply(lambda d: d[d.x == d.x.max()].auc.mean())
    for n in (10, 25):
        q = nt[nt.x == n]
        if len(q):
            drop = (q.groupby("site").auc.mean() - full.reindex(q.site.unique())).mean()
            mac(f"Sens{tag}Nt{n}", sg(drop))
    for k in ("prev_scope", "prev_erm"):
        q = S[S.kind == k]
        for pi in (0.1, 0.5, 0.9):
            z = q[np.isclose(q.x, pi)]
            if len(z):
                mac(f"Sens{tag}{k}{int(pi * 100)}Auc", f3(z.auc.mean())); mac(f"Sens{tag}{k}{int(pi * 100)}Bacc", f3(z.bacc.mean()))

with open("tables/numbers_rev.tex", "w") as f:
    for k in sorted(MAC):
        f.write(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}\n")
print(pd.DataFrame(summary).round(4).to_string())
print(BD.round(3).to_string())
print("macros", len(MAC))
