"""Second-audit statistics, generated only from result files (no model is fitted here).
1. Paired bootstrap of the held-out AUC difference between SCOPE and (a) ERM on the same three-encoder embedding,
   (b) the strongest competing method at that hospital, chosen on the test AUC itself (an oracle choice that
   favours the competitor), per held-out hospital and for the mean over hospitals (hierarchical bootstrap with
   the hospitals fixed). CT patients are resampled; histology patches are resampled by slide (cluster bootstrap).
   Holm correction over the hospitals of one dataset and comparison.
2. Sensitivity of SCOPE to the inverse L2 strength C (leave-one-source-out) and to the gate threshold m
   (controlled confounding on chest CT).
3. Deep domain-generalisation heads trained on the final embedding against SCOPE (leave-one-source-out, and
   controlled confounding on the same training draws, repetitions 0-2).
4. Paired Wilcoxon signed-rank tests across ordered source triples of the confounding protocol.
Writes tables/loso_sig.tex, tables/sens_c.tex, tables/sens_m.tex, tables/deep.tex and tables/numbers_a2.tex.
usage: audit2_stats.py   (run from ~/fragmm, CPU job, after the audit2_* jobs)"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon

os.makedirs("tables", exist_ok=True)
BS = chr(92)
NUM = {}
DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
B = 5000
SITE = {"Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC", "CCCCII": "CC-CCII",
        "H0": "Hospital 0", "H1": "Hospital 1", "H2": "Hospital 2", "H3": "Hospital 3", "H4": "Hospital 4"}
KEY = {"Morozov": "Mosmed", "Rahimzadeh": "Ctset", "SPGC": "Spgc", "CCCCII": "Ccccii",
       "H0": "HZero", "H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour"}
FAM = {"erm": "ERM", "rw": "Re-weighting", "erase": "Source erasure", "wisce": "WISCE", "srcnorm": "Standardisation"}
ENC = {"bclip": "BiomedCLIP", "dinov2": "DINOv2", "dom": "domain encoder", "concat": "all encoders"}
DEEP = {"deep_mlp": "MLP head", "deep_groupdro": "GroupDRO head", "deep_dann": "DANN head", "deep_cdann": "CDANN head"}


def num(name, v, fmt="{:.3f}"):
    name = "".join(DIG.get(ch, ch) for ch in name if ch.isalnum())
    NUM[name] = v if isinstance(v, str) else fmt.format(v)
    return NUM[name]


def fmt_pb(p):
    """bootstrap or rank-test p-value with its relation, for LaTeX math mode: the text writes $p\\macro$."""
    return "<0.001" if p < 1e-3 else f"={p:.3f}"


def mname(k):
    if k in DEEP:
        return DEEP[k]
    f, e = k.split("_", 1)
    return f"{FAM.get(f, f)}, {ENC.get(e, e)}"


def mtext(k):
    """method name for running text, e.g. re-weighting on BiomedCLIP, the GroupDRO head."""
    if k in DEEP:
        return "the " + DEEP[k]
    f, e = k.split("_", 1)
    fam = {"erm": "ERM", "rw": "re-weighting", "erase": "source erasure", "wisce": "WISCE", "srcnorm": "standardisation"}
    enc = {"bclip": "BiomedCLIP", "dinov2": "DINOv2", "dom": "the domain encoder", "concat": "all encoders"}
    return f"{fam.get(f, f)} on {enc.get(e, e)}"


def auc_bin(t, p):
    n1 = int(t.sum()); n0 = len(t) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, P, classes):
    """macro one-vs-rest AUC over the classes present, identical to deconf.score."""
    a = [auc_bin(y == c, P[:, classes.index(c)]) for c in classes if 0 < (y == c).sum() < len(y)]
    a = [x for x in a if not np.isnan(x)]
    return float(np.mean(a)) if a else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj


def boot_p(d):
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


# ------------------------------------------------------------------ 1. paired bootstrap, leave-one-source-out
SIG_ROWS = []
for kind, var, dname, tag in [("ct", "roi", "Chest CT", "Ct"), ("camelyon", "stain", "Histopathology", "Cam")]:
    files = sorted(glob.glob(f"results/lpreds/{kind}_{var}_*.npz"))
    if not files:
        print("no predictions for", kind); continue
    slide = None
    if kind == "camelyon":
        fz = np.load(f"features/camelyon_{var}_dinov2.npz", allow_pickle=True)
        slide = (fz["src"].astype(str), fz["pid"].astype(str), fz["cls"].astype(str))
    final = json.load(open(f"results/final_{kind}_{var}.json"))["loso"] if os.path.exists(f"results/final_{kind}_{var}.json") else {}
    rows, mats = [], {}
    rng = np.random.default_rng(0)
    for f in files:
        v = os.path.basename(f)[len(f"{kind}_{var}_"):-4]
        z = np.load(f, allow_pickle=True)
        y, classes = z["y"].astype(str), [str(c) for c in z["classes"]]
        P = {k: z[k] for k in z.files if k not in ("y", "classes")}
        dz = f"results/lpreds/deep_{kind}_{var}_{v}.npz"
        if os.path.exists(dz):
            zd = np.load(dz, allow_pickle=True)
            assert (zd["y"].astype(str) == y).all(), "deep predictions not aligned"
            P.update({k: zd[k] for k in zd.files if k.startswith("deep_")})
        if v in final and abs(auc(y, P["scope"], classes) - final[v]["scope"]["auc"]) > 1e-6:
            print("WARNING", kind, v, "saved SCOPE predictions differ from the reported run", flush=True)
        if slide is not None:
            m = slide[0] == v
            assert (slide[2][m] == y).all(), "slide ids not aligned"
            groups = slide[1][m]
        else:
            groups = np.arange(len(y)).astype(str)
        point = {k: auc(y, p, classes) for k, p in P.items()}
        # a competitor whose predictions equal SCOPE's (ungated standardisation when the gate is open) is not a competitor
        same = [k for k in P if k not in ("scope", "scope_sel") and np.allclose(P[k], P["scope"], atol=1e-9)]
        num(f"sig{tag}{KEY[v]}Same", ", ".join(mname(k) for k in same) if same else "none")
        comp = {k: a for k, a in point.items() if k not in ("scope", "scope_sel") and k not in same}
        num(f"sig{tag}NComp", str(len(comp)))
        best = max(comp, key=comp.get)
        bdeep = max((k for k in comp if k.startswith("deep_")), key=comp.get, default=None)
        use = ["scope", "erm_concat", best] + ([bdeep] if bdeep and bdeep != best else [])
        ug = np.unique(groups); idx = [np.where(groups == g)[0] for g in ug]
        A = np.empty((B, len(use)))
        for b in range(B):
            ii = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
            A[b] = [auc(y[ii], P[k][ii], classes) for k in use]
        mats[v] = (use, A)
        dE, dB = A[:, 0] - A[:, 1], A[:, 0] - A[:, use.index(best)]
        r = dict(site=v, n=len(y), units=len(ug), scope=point["scope"], scope_lo=np.nanpercentile(A[:, 0], 2.5),
                 scope_hi=np.nanpercentile(A[:, 0], 97.5), erm=point["erm_concat"], dE=point["scope"] - point["erm_concat"],
                 dE_lo=np.nanpercentile(dE, 2.5), dE_hi=np.nanpercentile(dE, 97.5), pE=boot_p(dE), best=best,
                 best_auc=point[best], dB=point["scope"] - point[best], dB_lo=np.nanpercentile(dB, 2.5),
                 dB_hi=np.nanpercentile(dB, 97.5), pB=boot_p(dB))
        if bdeep:
            dD = A[:, 0] - A[:, use.index(bdeep)]
            r.update(deep=bdeep, deep_auc=point[bdeep], dD=point["scope"] - point[bdeep],
                     dD_lo=np.nanpercentile(dD, 2.5), dD_hi=np.nanpercentile(dD, 97.5), pD=boot_p(dD))
        rows.append(r); print(kind, r, flush=True)
    R = pd.DataFrame(rows)
    R["pE_holm"], R["pB_holm"] = holm(R.pE), holm(R.pB)
    if "pD" in R:
        R["pD_holm"] = holm(R.pD.fillna(1.0))
    # mean over hospitals: average the b-th resample of every hospital (hospitals fixed, cases resampled)
    mE = np.mean([A[:, 0] - A[:, 1] for _, (u, A) in mats.items()], 0)
    mB = np.mean([A[:, 0] - A[:, u.index(R.set_index("site").loc[v, "best"])] for v, (u, A) in mats.items()], 0)
    mS = np.mean([A[:, 0] for _, (u, A) in mats.items()], 0)
    num(f"sig{tag}MeanErmDelta", R.dE.mean()); num(f"sig{tag}MeanErmLo", np.percentile(mE, 2.5))
    num(f"sig{tag}MeanErmHi", np.percentile(mE, 97.5)); num(f"sig{tag}MeanErmP", fmt_pb(boot_p(mE)))
    num(f"sig{tag}MeanBestDelta", R.dB.mean()); num(f"sig{tag}MeanBestLo", np.percentile(mB, 2.5))
    num(f"sig{tag}MeanBestHi", np.percentile(mB, 97.5)); num(f"sig{tag}MeanBestP", fmt_pb(boot_p(mB)))
    MEAN = dict(site="Mean", scope=R.scope.mean(), scope_lo=np.percentile(mS, 2.5), scope_hi=np.percentile(mS, 97.5),
                dE=R.dE.mean(), dE_lo=np.percentile(mE, 2.5), dE_hi=np.percentile(mE, 97.5), pE_holm=boot_p(mE),
                dB=R.dB.mean(), dB_lo=np.percentile(mB, 2.5), dB_hi=np.percentile(mB, 97.5), pB_holm=boot_p(mB))
    for _, r in R.iterrows():
        k = f"sig{tag}{KEY[r.site]}"
        num(k + "ErmDelta", r.dE); num(k + "ErmLo", r.dE_lo); num(k + "ErmHi", r.dE_hi); num(k + "ErmP", fmt_pb(r.pE_holm))
        num(k + "BestDelta", r.dB); num(k + "BestLo", r.dB_lo); num(k + "BestHi", r.dB_hi); num(k + "BestP", fmt_pb(r.pB_holm))
        num(k + "BestName", mname(r.best)); num(k + "BestAuc", r.best_auc)
        num(k + "BestGap", abs(r.dB)); num(k + "ErmGap", abs(r.dE))          # magnitudes for running text
        num(k + "BestText", mtext(r.best))
    num(f"sig{tag}NErmBetter", str(int(((R.pE_holm < 0.05) & (R.dE > 0)).sum())))
    num(f"sig{tag}NErmWorse", str(int(((R.pE_holm < 0.05) & (R.dE < 0)).sum())))
    num(f"sig{tag}NBestWorse", str(int(((R.pB_holm < 0.05) & (R.dB < 0)).sum())))
    num(f"sig{tag}NBestBetter", str(int(((R.pB_holm < 0.05) & (R.dB > 0)).sum())))
    num(f"sig{tag}NSites", str(len(R)))
    lo_u, hi_u = int(R.units.min()), int(R.units.max())
    num(f"sig{tag}Units", "patients" if kind == "ct" else (f"{lo_u} slides" if lo_u == hi_u else f"{lo_u} to {hi_u} slides"))
    if "dD" in R:
        num(f"sig{tag}NDeepBetter", str(int(((R.pD_holm < 0.05) & (R.dD > 0)).sum())))
        num(f"sig{tag}NDeepWorse", str(int(((R.pD_holm < 0.05) & (R.dD < 0)).sum())))
    R["dataset"] = dname
    SIG_ROWS.append((R, MEAN))
    pd.concat([R, pd.DataFrame([MEAN])]).to_csv(f"results/loso_sig_{kind}.csv", index=False)

if SIG_ROWS:
    L = [BS + "begin{tabular}{llcccc}", BS + "toprule",
         f"Dataset & Held-out source & SCOPE AUC & $\\Delta$AUC vs ERM, all & Strongest competitor & $\\Delta$AUC vs strongest {BS}{BS}",
         BS + "midrule"]

    def cell(d, lo, hi, p):
        s = f"${d:+.3f}$ [${lo:+.3f}$, ${hi:+.3f}$]"          # math mode, so that the minus sign is typeset
        return s + ("$^{*}$" if p < 0.05 else "")
    for k, (R, M) in enumerate(SIG_ROWS):
        for j, (_, r) in enumerate(R.iterrows()):
            L.append(f"{r.dataset if j == 0 else ''} & {SITE[r.site]} & {r.scope:.3f} [{r.scope_lo:.3f}, {r.scope_hi:.3f}] & "
                     f"{cell(r.dE, r.dE_lo, r.dE_hi, r.pE_holm)} & {mname(r.best)} ({r.best_auc:.3f}) & "
                     f"{cell(r.dB, r.dB_lo, r.dB_hi, r.pB_holm)} {BS}{BS}")
        L.append(f" & Mean & {M['scope']:.3f} [{M['scope_lo']:.3f}, {M['scope_hi']:.3f}] & "
                 f"{cell(M['dE'], M['dE_lo'], M['dE_hi'], M['pE_holm'])} & per hospital & "
                 f"{cell(M['dB'], M['dB_lo'], M['dB_hi'], M['pB_holm'])} {BS}{BS}")
        if k < len(SIG_ROWS) - 1:
            L.append(BS + "midrule")
    L += [BS + "bottomrule", BS + "end{tabular}"]
    open("tables/loso_sig.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ 2a. sensitivity to C (leave-one-source-out)
CS = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]
sens = {}
for kind, var, tag in [("ct", "roi", "Ct"), ("camelyon", "stain", "Cam")]:
    for c in CS:
        p = f"results/lp_{kind}_{var}.json" if c == "0.05" else f"results/sens_C{c}_{kind}_{var}.json"
        if not os.path.exists(p):
            continue
        res = json.load(open(p))["loso"]
        for m in ("scope", "scope_sel"):
            a = [d[m]["auc"] for d in res.values() if m in d]; b = [d[m]["bacc"] for d in res.values() if m in d]
            if a:
                sens[(tag, c, m)] = (np.mean(a), np.mean(b))
if sens:
    L = [BS + "begin{tabular}{lcccc}", BS + "toprule",
         f"& {BS}multicolumn{{2}}{{c}}{{Chest CT}} & {BS}multicolumn{{2}}{{c}}{{Histopathology}} {BS}{BS}",
         f"{BS}cmidrule(lr){{2-3}}{BS}cmidrule(lr){{4-5}}", f"$C$ & AUC & bAcc & AUC & bAcc {BS}{BS}", BS + "midrule"]
    for c in CS:
        cells = []
        for tag in ("Ct", "Cam"):
            a = sens.get((tag, c, "scope"))
            cells += [f"{a[0]:.3f}", f"{a[1]:.3f}"] if a else ["--", "--"]
            if a:
                num(f"sensC{tag}{c.replace('.', 'p')}Auc", a[0]); num(f"sensC{tag}{c.replace('.', 'p')}Bacc", a[1])
        lab = f"{c}{BS}textsuperscript{{{BS}dag}}" if c == "0.05" else c
        L.append(f"{lab} & " + " & ".join(cells) + f" {BS}{BS}")
    L += [BS + "bottomrule", BS + "end{tabular}"]
    open("tables/sens_c.tex", "w").write("\n".join(L) + "\n")
    for tag in ("Ct", "Cam"):
        a = [sens[(tag, c, "scope")][0] for c in CS if (tag, c, "scope") in sens]
        b = [sens[(tag, c, "scope")][1] for c in CS if (tag, c, "scope") in sens]
        if a:
            num(f"sensC{tag}AucMin", min(a)); num(f"sensC{tag}AucMax", max(a))
            num(f"sensC{tag}BaccMin", min(b)); num(f"sensC{tag}BaccMax", max(b))

# ------------------------------------------------------------------ 2b. sensitivity to the gate threshold m (confounding, CT)
MS = ["2", "5", "10", "20"]
RH = [0.9, 0.95, 1.0]       # at rho = 1 no training hospital holds two classes, so the gate is closed for every m
RT = [0.9, 0.95]            # table columns
sm = {}
for m in MS:
    p = "results/final_ct_roi_conf.csv" if m == "5" else f"results/sens_m{m}_ct_roi_conf.csv"
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p)
    cfg = d[d.method == "_cfg"].copy()
    cfg["open"] = cfg.cfg.map(lambda s: float(json.loads(s).get("lam", 0.0)) > 0)
    d = d[d.method == "scope"]
    for rho in RH:
        e = d[np.isclose(d.rho, rho)]
        o = cfg[np.isclose(cfg.rho, rho)]
        if len(e):
            sm[(m, rho)] = (e.auc.mean(), e.bacc.mean(), 100 * o.open.mean())
if sm:
    for m in MS:
        for rho in RH:
            a = sm.get((m, rho))
            if a:
                t = f"sensM{m}R{int(round(rho * 100))}"
                num(t + "Auc", a[0]); num(t + "Bacc", a[1]); num(t + "Open", a[2], "{:.0f}")
    for rho in RT:
        b = [sm[(m, rho)][1] for m in MS if (m, rho) in sm]; a = [sm[(m, rho)][0] for m in MS if (m, rho) in sm]
        if b:
            num(f"sensMRangeR{int(round(rho * 100))}Bacc", max(b) - min(b)); num(f"sensMRangeR{int(round(rho * 100))}Auc", max(a) - min(a))
    L = [BS + "begin{tabular}{lcccccc}", BS + "toprule",
         "".join(f"& {BS}multicolumn{{3}}{{c}}{{$\\rho={r:g}$}} " for r in RT) + f"{BS}{BS}",
         "".join(f"{BS}cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(RT))),
         "$m$ " + "& Gate open & AUC & bAcc " * len(RT) + f"{BS}{BS}", BS + "midrule"]
    for m in MS:
        cells = []
        for rho in RT:
            a = sm.get((m, rho))
            cells += [f"{a[2]:.0f}{BS}%", f"{a[0]:.3f}", f"{a[1]:.3f}"] if a else ["--", "--", "--"]
        lab = f"{m}{BS}textsuperscript{{{BS}dag}}" if m == "5" else m
        L.append(f"{lab} & " + " & ".join(cells) + f" {BS}{BS}")
    L += [BS + "bottomrule", BS + "end{tabular}"]
    open("tables/sens_m.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ 3. deep heads against SCOPE
DM = ["mlp", "groupdro", "dann", "cdann"]
DEEPT = {}
for kind, var, tag in [("ct", "roi", "Ct"), ("camelyon", "stain", "Cam")]:
    p = f"results/deep_final_{kind}_{var}.csv"
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p)
    lo = d[d.protocol == "loso"]
    for m in DM:
        e = lo[lo.method == m]
        if not len(e):
            continue
        s_auc = e.groupby("seed").auc.mean(); s_b = e.groupby("seed").bacc.mean()   # mean over hospitals, per seed
        DEEPT[(tag, "loso", m)] = (s_auc.mean(), s_auc.std(ddof=1), s_b.mean(), s_b.std(ddof=1))
        num(f"deep{tag}{m.capitalize()}Auc", s_auc.mean()); num(f"deep{tag}{m.capitalize()}Bacc", s_b.mean())
        num(f"deep{tag}{m.capitalize()}AucSd", s_auc.std(ddof=1))
    cf = d[d.protocol == "conf"]
    for rho in (0.95, 1.0):
        for m in DM:
            e = cf[(cf.method == m) & np.isclose(cf.rho, rho)]
            if len(e):
                DEEPT[(tag, rho, m)] = (e.auc.mean(), e.bacc.mean())
                num(f"deep{tag}{m.capitalize()}R{int(rho * 100)}Auc", e.auc.mean())
                num(f"deep{tag}{m.capitalize()}R{int(rho * 100)}Bacc", e.bacc.mean())
    fj, fc = f"results/final_{kind}_{var}.json", f"results/final_{kind}_{var}_conf.csv"
    if os.path.exists(fj):
        res = json.load(open(fj))["loso"]
        DEEPT[(tag, "loso", "scope")] = (np.mean([x["scope"]["auc"] for x in res.values()]), np.nan,
                                         np.mean([x["scope"]["bacc"] for x in res.values()]), np.nan)
    if os.path.exists(fc):
        c = pd.read_csv(fc)
        for rho in (0.95, 1.0):
            e = c[(c.method == "scope") & np.isclose(c.rho, rho) & (c.rep <= 2)]   # the same training draws as the deep heads
            if len(e):
                DEEPT[(tag, rho, "scope")] = (e.auc.mean(), e.bacc.mean())
                num(f"deep{tag}ScopeR{int(rho * 100)}Auc", e.auc.mean()); num(f"deep{tag}ScopeR{int(rho * 100)}Bacc", e.bacc.mean())
if DEEPT:
    hdr = [("Ct", "loso"), ("Cam", "loso"), ("Ct", 0.95), ("Ct", 1.0), ("Cam", 0.95), ("Cam", 1.0)]
    L = [BS + "begin{tabular}{lcccccc}", BS + "toprule",
         f"& {BS}multicolumn{{2}}{{c}}{{Unseen hospital}} & {BS}multicolumn{{2}}{{c}}{{Chest CT, confounded}} & "
         f"{BS}multicolumn{{2}}{{c}}{{Histology, confounded}} {BS}{BS}",
         f"{BS}cmidrule(lr){{2-3}}{BS}cmidrule(lr){{4-5}}{BS}cmidrule(lr){{6-7}}",
         f"Classifier & CT & Histology & $\\rho=0.95$ & $\\rho=1$ & $\\rho=0.95$ & $\\rho=1$ {BS}{BS}", BS + "midrule"]
    NAME = {"mlp": "MLP head (ERM)", "groupdro": "GroupDRO head", "dann": "DANN head", "cdann": "CDANN head", "scope": "SCOPE"}
    for m in DM + ["scope"]:
        cells = []
        for tag, w in hdr:
            a = DEEPT.get((tag, w, m))
            if a is None:
                cells.append("--")
            elif w == "loso":
                cells.append(f"{a[0]:.3f} / {a[2]:.3f}")
            else:
                cells.append(f"{a[0]:.3f} / {a[1]:.3f}")
        if m == "scope":
            L.append(BS + "midrule")
        L.append(f"{NAME[m]} & " + " & ".join(cells) + f" {BS}{BS}")
    L += [BS + "bottomrule", BS + "end{tabular}"]
    open("tables/deep.tex", "w").write("\n".join(L) + "\n")
    for tag in ("Ct", "Cam"):
        for rho in (0.95, 1.0):                                    # best head under confounding, for running text
            v = [DEEPT[(tag, rho, m)] for m in DM if (tag, rho, m) in DEEPT]
            if v:
                num(f"deep{tag}MaxR{int(rho * 100)}Auc", max(a for a, _ in v)); num(f"deep{tag}MaxR{int(rho * 100)}Bacc", max(b for _, b in v))
                num(f"deep{tag}MinR{int(rho * 100)}Auc", min(a for a, _ in v)); num(f"deep{tag}MinR{int(rho * 100)}Bacc", min(b for _, b in v))
        cand = [(DEEPT[(tag, "loso", m)][0], m) for m in DM if (tag, "loso", m) in DEEPT]
        if cand:
            num(f"deep{tag}AucMin", min(a for a, _ in cand)); num(f"deep{tag}AucMax", max(a for a, _ in cand))
            a, m = max(cand)
            num(f"deep{tag}BestAuc", a)
            num(f"deep{tag}BestName", {"mlp": "the MLP head", "groupdro": "GroupDRO", "dann": "DANN", "cdann": "CDANN"}[m])
            num(f"deep{tag}BestAucSd", DEEPT[(tag, "loso", m)][1])

# ------------------------------------------------------------------ 4. Wilcoxon signed-rank over confounding triples
for kind, var, tag in [("ct", "roi", "Ct"), ("camelyon", "stain", "Cam")]:
    p = f"results/final_{kind}_{var}_conf.csv"
    if not os.path.exists(p):
        continue
    d = pd.read_csv(p); d = d[d.method != "_cfg"]
    g = d.groupby(["A", "B", "C", "rho", "method"])[["auc", "bacc"]].mean().reset_index()
    for comp, ctag in [("erm_concat", "Erm"), ("srcnorm_concat", "Std"), ("erm_bclip", "Bclip")]:
        for rho in (0.5, 0.9, 0.95, 1.0):
            for met in ("auc", "bacc"):
                a = g[(g.method == "scope") & np.isclose(g.rho, rho)].set_index(["A", "B", "C"])[met]
                b = g[(g.method == comp) & np.isclose(g.rho, rho)].set_index(["A", "B", "C"])[met]
                j = a.index.intersection(b.index)
                if len(j) < 5:
                    continue
                diff = (a.loc[j] - b.loc[j]).values
                try:
                    pv = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                except ValueError:
                    pv = 1.0
                t = f"wil{tag}{ctag}{met.capitalize()}R{int(rho * 100)}"
                num(t + "P", fmt_pb(pv)); num(t + "Wins", str(int((diff > 0).sum()))); num(t + "N", str(len(j)))
                num(t + "Med", float(np.median(diff)))

# ------------------------------------------------------------------ 5. cost per image
if os.path.exists("results/time_cost.json"):
    tc = json.load(open("results/time_cost.json"))
    num("costMsPerImageCt", 1000.0 / tc["ips_all_ct"], "{:.1f}")
    num("costMsPerImageCam", 1000.0 / tc["ips_all_camelyon"], "{:.1f}")
    num("costScopeFitMs", 1000.0 * tc["scope_fit_s"], "{:.0f}")
    num("costScopePredictMs", 1000.0 * tc["scope_predict_s"], "{:.1f}")

with open("tables/numbers_a2.tex", "w") as f:
    for k, v in sorted(NUM.items()):
        f.write(f"{BS}newcommand{{{BS}{k}}}{{{v}}}\n")
print(json.dumps(NUM, indent=1))
