"""Statistics and LaTeX outputs for SCOPE-v2 (gated per-hospital standardisation of an encoder ensemble).
Writes tables/v2_loso.tex, v2_conf.tex, v2_matched.tex and tables/numbers_v2.tex (macros)."""
import glob, os, re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

B = 5000
rng = np.random.default_rng(0)
MAC = {}
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def mac(name, val):
    name = re.sub(r"[^A-Za-z0-9]", "", name)
    MAC["".join(W.get(c, c) for c in name)] = val


def f3(x):
    return f"{x:.3f}"


def fs(x):
    return f"${x:+.3f}$".replace("+", "+")


def fp(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def auc(y, P, classes):
    a = [roc_auc_score(y == c, P[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a))


def bacc(y, P, classes):
    return float(balanced_accuracy_score(y, np.array(classes)[P.argmax(1)]))


def boot_idx(cl):
    u, inv = np.unique(cl, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(u))]
    while True:
        pick = rng.integers(len(u), size=len(u))
        yield np.concatenate([groups[k] for k in pick])


def paired(y, Pa, Pb, classes, cl):
    d0 = auc(y, Pa, classes) - auc(y, Pb, classes)
    g, d = boot_idx(cl), []
    while len(d) < B:
        ix = next(g)
        if len(set(y[ix])) < len(set(y)):
            continue
        d.append(auc(y[ix], Pa[ix], classes) - auc(y[ix], Pb[ix], classes))
    d = np.array(d)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return d0, np.percentile(d, 2.5), np.percentile(d, 97.5), max(p, 1 / B), d


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out


SCOPE, ERM = "srcnorm_ens", "erm_ens"
DATA = {"Ct": ("ct_roi", None), "Cam": ("camelyon_stain", "features/camelyon_stain_uni2.npz"),
        "Isic": ("isic_sog", None), "Fund": ("fundus_fov", None)}
SITE = {"CCCCII": "CC-CCII", "Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC"}
rows = []
for tag, (pref, featf) in DATA.items():
    files = sorted(glob.glob(f"results/carp_preds/{pref}_*.npz"))
    if not files:
        continue
    pidmap = None
    if featf:
        d = np.load(featf, allow_pickle=True)
        pidmap = (d["src"].astype(str), d["pid"].astype(str))
    hosp, per = [], {}
    for f in files:
        v = f[len(f"results/carp_preds/{pref}_"):-4]
        z = np.load(f, allow_pickle=True)
        y, classes = z["y"], list(z["classes"])
        meth = [k for k in z.files if k not in ("y", "classes", "pid")]
        per[v] = {k: z[k] for k in meth}; per[v]["_y"] = y; per[v]["_c"] = classes
        if pidmap is not None:
            cl = np.array([p.split(":")[0] + ":" + p.split(":")[1] for p in pidmap[1][pidmap[0] == v]])
        else:
            cl = np.arange(len(y))
        per[v]["_cl"] = cl
        hosp.append(v)
    meths = [k for k in per[hosp[0]] if not k.startswith("_")]
    A = pd.DataFrame({v: {k: auc(per[v]["_y"], per[v][k], per[v]["_c"]) for k in meths} for v in hosp})
    Bc = pd.DataFrame({v: {k: bacc(per[v]["_y"], per[v][k], per[v]["_c"]) for k in meths} for v in hosp})
    A["mean"], Bc["mean"] = A.mean(1), Bc.mean(1)
    A.round(4).to_csv(f"results/v2_loso_auc_{tag}.csv"); Bc.round(4).to_csv(f"results/v2_loso_bacc_{tag}.csv")
    comp = [k for k in meths if k not in (SCOPE,) and not k.startswith("auto")
            and not all(abs(A.loc[k, v] - A.loc[SCOPE, v]) < 1e-9 for v in hosp)]
    best = max(comp, key=lambda k: A.loc[k, "mean"])
    mac(f"vtwo{tag}BestName", best.replace("_", "-"))
    ps_e, ps_b, recs = [], [], []
    for v in hosp:
        y, c, cl = per[v]["_y"], per[v]["_c"], per[v]["_cl"]
        de = paired(y, per[v][SCOPE], per[v][ERM], c, cl)
        db = paired(y, per[v][SCOPE], per[v][best], c, cl)
        ps_e.append(de[3]); ps_b.append(db[3]); recs.append((v, de, db))
    he, hb = holm(np.array(ps_e)), holm(np.array(ps_b))
    for (v, de, db), pe, pb in zip(recs, he, hb):
        rows.append(dict(data=tag, site=SITE.get(v, v), scope=A.loc[SCOPE, v], erm=A.loc[ERM, v], best=A.loc[best, v],
                         de=de[0], delo=de[1], dehi=de[2], pe=pe, db=db[0], dblo=db[1], dbhi=db[2], pb=pb,
                         sb=Bc.loc[SCOPE, v], eb=Bc.loc[ERM, v]))
    # hierarchical mean difference
    for lab, ref in (("Erm", ERM), ("Best", best)):
        md = np.mean([r[1][0] if lab == "Erm" else r[2][0] for r in recs])
        dd = np.mean([ (r[1][4] if lab == "Erm" else r[2][4]) for r in recs], 0)
        p = max(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), 1 / B)
        mac(f"vtwo{tag}Mean{lab}Delta", fs(md)); mac(f"vtwo{tag}Mean{lab}Lo", fs(np.percentile(dd, 2.5)))
        mac(f"vtwo{tag}Mean{lab}Hi", fs(np.percentile(dd, 97.5))); mac(f"vtwo{tag}Mean{lab}P", fp(p))
    if tag == "Ct":
        sub = [r for r in recs if r[0] != "CCCCII"]
        dd = np.mean([r[1][4] for r in sub], 0)
        mac("vtwoCtMeanErmDeltaNoCC", fs(np.mean([r[1][0] for r in sub])))
        mac("vtwoCtMeanErmLoNoCC", fs(np.percentile(dd, 2.5))); mac("vtwoCtMeanErmHiNoCC", fs(np.percentile(dd, 97.5)))
        mac("vtwoCtMeanErmPNoCC", fp(max(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), 1 / B)))
    mac(f"vtwo{tag}NErmBetter", str(sum((r[1][0] > 0) and (pe < 0.05) for r, pe in zip(recs, he))))
    mac(f"vtwo{tag}NErmWorse", str(sum((r[1][0] < 0) and (pe < 0.05) for r, pe in zip(recs, he))))
    mac(f"vtwo{tag}NBestWorse", str(sum((r[2][0] < 0) and (pb < 0.05) for r, pb in zip(recs, hb))))
    mac(f"vtwo{tag}NSites", str(len(hosp)))
    for k in meths:
        mac(f"vtwo{tag}{k}Auc", f3(A.loc[k, "mean"])); mac(f"vtwo{tag}{k}Bacc", f3(Bc.loc[k, "mean"]))
    for v in hosp:
        for k in meths:
            mac(f"vtwo{tag}{v}{k}Auc", f3(A.loc[k, v]))

R = pd.DataFrame(rows); R.to_csv("results/v2_loso_sig.csv", index=False)
DN = {"Ct": "Chest CT", "Cam": "Histopathology", "Isic": "Dermatology", "Fund": "Fundus"}
with open("tables/v2_loso.tex", "w") as f:
    f.write("\\begin{tabular}{llccccc}\n\\toprule\nData & Held-out site & SCOPE-v2 & ERM & $\\Delta$ [95\\% CI] & $p$ & bAcc SCOPE-v2 / ERM \\\\\n\\midrule\n")
    for tag in DN:
        for _, r in R[R.data == tag].iterrows():
            f.write(f"{DN[tag]} & {r.site} & {r.scope:.3f} & {r.erm:.3f} & ${r.de:+.3f}$ [${r.delo:+.3f}$, ${r.dehi:+.3f}$] & {'$<$0.001' if r.pe < 0.001 else f'{r.pe:.3f}'} & {r.sb:.3f} / {r.eb:.3f} \\\\\n")
        if (R.data == tag).any():
            f.write(f"{DN[tag]} & Mean & {MAC['vtwo'+tag+'srcnormensAuc']} & {MAC['vtwo'+tag+'ermensAuc']} & {MAC['vtwo'+tag+'MeanErmDelta']} [{MAC['vtwo'+tag+'MeanErmLo']}, {MAC['vtwo'+tag+'MeanErmHi']}] & ${MAC['vtwo'+tag+'MeanErmP'].replace('<','<').lstrip('=')}$ & {MAC['vtwo'+tag+'srcnormensBacc']} / {MAC['vtwo'+tag+'ermensBacc']} \\\\\n\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- controlled confounding
crow = []
for tag, fn in (("Ct", "results/auto_ct_conf.csv"), ("Cam", "results/auto_cam_conf.csv"), ("Isic", "results/auto_isic_conf.csv"), ("Fund", "results/auto_fundus_conf.csv")):
    if not os.path.exists(fn):
        continue
    d = pd.read_csv(fn)
    sc = d[((d.method == SCOPE) & (d.rho < 1)) | ((d.method == ERM) & (d.rho == 1))].copy(); sc["method"] = "scope2"
    d = pd.concat([d, sc])
    tri = d.groupby(["method", "rho", "A", "B", "C"])[["auc", "bacc"]].mean().reset_index()
    for rho in sorted(d.rho.unique()):
        for k in ("scope2", ERM, SCOPE, "auto", "carp_ens"):
            t = tri[(tri.method == k) & (tri.rho == rho)]
            if len(t):
                crow.append(dict(data=tag, rho=rho, method=k, auc=t.auc.mean(), bacc=t.bacc.mean(), n=len(t)))
                r = "R" + str(int(round(rho * 100)))
                mac(f"vtwoConf{tag}{k}{r}Auc", f3(t.auc.mean())); mac(f"vtwoConf{tag}{k}{r}Bacc", f3(t.bacc.mean()))
        a = tri[(tri.method == "scope2") & (tri.rho == rho)].set_index(["A", "B", "C"])
        b = tri[(tri.method == ERM) & (tri.rho == rho)].set_index(["A", "B", "C"]).loc[a.index]
        r = "R" + str(int(round(rho * 100)))
        for m in ("auc", "bacc"):
            dif = a[m] - b[m]
            p = stats.wilcoxon(dif).pvalue if (dif != 0).any() else 1.0
            mac(f"vtwoConf{tag}{m}{r}P", fp(p)); mac(f"vtwoConf{tag}{m}{r}Wins", str(int((dif > 0).sum())))
            mac(f"vtwoConf{tag}{m}{r}N", str(len(dif)))
            byc = dif.groupby(level="C").mean()
            mac(f"vtwoConf{tag}{m}{r}NC", str(len(byc))); mac(f"vtwoConf{tag}{m}{r}WinsC", str(int((byc > 0).sum())))
C = pd.DataFrame(crow); C.to_csv("results/v2_conf_summary.csv", index=False)
with open("tables/v2_conf.tex", "w") as f:
    rhos = sorted(C.rho.unique())
    f.write("\\begin{tabular}{ll" + "c" * len(rhos) + "}\n\\toprule\nData & Method & " + " & ".join(f"$\\rho={r:g}$" for r in rhos) + " \\\\\n\\midrule\n")
    nm = {"scope2": "SCOPE-v2", ERM: "ERM", SCOPE: "Ungated standardisation", "auto": "Nested selection", "carp_ens": "CARP"}
    for tag in DN:
        for k in nm:
            t = C[(C.data == tag) & (C.method == k)].set_index("rho")
            if len(t):
                f.write(f"{DN[tag]} & {nm[k]} & " + " & ".join(f"{t.auc[r]:.3f} / {t.bacc[r]:.3f}" for r in rhos) + " \\\\\n")
        f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- matched comparison with fine-tuned CNNs
mrow = []
for v in ("Morozov", "Rahimzadeh", "SPGC"):
    fn = f"results/carp_preds/matched_roi_{v}.npz"
    if not os.path.exists(fn):
        continue
    z = np.load(fn, allow_pickle=True); classes = list(z["classes"]); pos = classes.index("COVID")
    s = pd.Series(z[SCOPE][:, pos], index=z["pid"]); yv = pd.Series((z["y"] == "COVID").astype(int), index=z["pid"])
    for cnn in ("resnet50", "ida", "roi_resnet50", "roi_ida", "lpft", "erm_ens"):
        if cnn == "erm_ens":
            p = pd.Series(z[ERM][:, pos], index=z["pid"])
        elif cnn == "lpft":
            fs_ = sorted(glob.glob(f"results/lpft/loso_{v}_erm_s*.npz"))
            if not fs_:
                continue
            p = pd.concat([pd.Series(np.load(x, allow_pickle=True)["p"], index=np.load(x, allow_pickle=True)["pid"].astype(str)) for x in fs_], axis=1).mean(1)
        else:
            fs_ = sorted(glob.glob(f"results/preds/cnn_{cnn}_loso_{v}_s*.csv"))
            if not fs_:
                continue
            p = pd.concat([pd.read_csv(x, index_col="pid").p for x in fs_], axis=1).mean(1)
        common = s.index.intersection(p.index)
        yy = yv[common].values
        Pa = np.stack([1 - s[common].values, s[common].values], 1); Pb = np.stack([1 - p[common].values, p[common].values], 1)
        de = paired(yy, Pa, Pb, [0, 1], np.arange(len(yy)))
        mrow.append(dict(site=SITE[v], cnn=cnn, scope=roc_auc_score(yy, Pa[:, 1]), cnn_auc=roc_auc_score(yy, Pb[:, 1]),
                         d=de[0], lo=de[1], hi=de[2], p=de[3], n=len(yy)))
M = pd.DataFrame(mrow)
if len(M):
    M["p_holm"] = np.nan
    net = M.cnn != "erm_ens"
    M.loc[net, "p_holm"] = holm(M[net].p.values); M.loc[~net, "p_holm"] = holm(M[~net].p.values)
    M.to_csv("results/v2_matched.csv", index=False)
    cnnm = M.cnn.isin(["resnet50", "ida", "roi_resnet50", "roi_ida"])
    mac("vtwoMatchedNSig", str(int(((M.p_holm < 0.05) & (M.d > 0) & cnnm).sum()))); mac("vtwoMatchedNTests", str(int(cnnm.sum())))
    for c in ("lpft", "erm_ens"):
        mm = M[M.cnn == c]
        mac(f"vtwoMatched{c}NSig", str(int(((mm.p_holm < 0.05) & (mm.d > 0)).sum()))); mac(f"vtwoMatched{c}NTests", str(len(mm)))
    for _, r in M.iterrows():
        k = r.site.replace("-", "")
        mac(f"vtwoMatched{k}ScopeAuc", f3(r.scope)); mac(f"vtwoMatched{k}{r.cnn}Auc", f3(r.cnn_auc))
    for c in M.cnn.unique():
        mac(f"vtwoMatchedMean{c}Auc", f3(M[M.cnn == c].cnn_auc.mean()))
    mac("vtwoMatchedMeanScopeAuc", f3(M.drop_duplicates("site").scope.mean()))
    nmc = {"resnet50": "ResNet-50", "ida": "IDA", "roi_resnet50": "ResNet-50 (Phase 1)", "roi_ida": "IDA (Phase 1)",
           "lpft": "BiomedCLIP LP-FT", "erm_ens": "ERM, same experts"}
    with open("tables/v2_matched.tex", "w") as f:
        f.write("\\begin{tabular}{llcccc}\n\\toprule\nHeld-out site & Comparator & Comparator AUC & SCOPE-v2 AUC & $\\Delta$ [95\\% CI] & $p_{\\mathrm{Holm}}$ \\\\\n\\midrule\n")
        for _, r in M.iterrows():
            f.write(f"{r.site} & {nmc[r.cnn]} & {r.cnn_auc:.3f} & {r.scope:.3f} & ${r.d:+.3f}$ [${r.lo:+.3f}$, ${r.hi:+.3f}$] & {'$<$0.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}'} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

with open("tables/numbers_v2.tex", "w") as f:
    for k, v in sorted(MAC.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(R.round(3).to_string()); print(C.round(3).to_string()); print(M.round(3).to_string() if len(M) else "no matched")
print("macros", len(MAC))
