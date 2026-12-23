"""Two control analyses of the Q1 audit v10 (PLAN_controls.md, written 2026-12-23 before the runs).

C1  pooled training and SCOPE-v2 without the single-class training sources (CT and glaucoma, the only collections
    that have such sources)
C2  ComBat with the class label as a protected covariate in the training hospitals (all six collections)

usage (from ~/fragmm):
  controls.py c1 <kind>   writes results/ctl_c1_<kind>.csv, results/ctl_c1_<kind>_boot.csv, results/ctl_c1_<kind>_folds.csv,
                          results/ctl_preds/c1_<kind>_<site>.npz
  controls.py c2 <kind>   writes results/ctl_c2_<kind>.csv, results/ctl_c2_<kind>_boot.csv, results/ctl_c2_<kind>_folds.csv,
                          results/ctl_preds/c2_<kind>_<site>.npz
  controls.py stats       writes results/ctl_checks.csv, tables/numbers_ctl.tex, tables/sup_ctl_c1.tex, tables/sup_ctl_c2.tex
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed

os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scope_rev import CFG, TEST_MIN, M_GATE, load, folds, layer, softmax_L, mauc
from baselines import C_REG
from deconf import cell_weights, score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

NJ = int(os.environ.get("NCPUS", "1"))
B = int(os.environ.get("B_BOOT", "2000"))
KINDS = ["ct", "camelyon", "isic", "fundus", "smdg", "cxr"]
TAG = {"ct": "Ct", "camelyon": "Cam", "isic": "Isic", "fundus": "Fund", "smdg": "Smdg", "cxr": "Cxr"}
NAME = {"ct": "CT", "camelyon": "Histology", "isic": "Dermoscopy", "fundus": "Fundus", "smdg": "Glaucoma",
        "cxr": "Chest X-ray"}
SITE_NM = {"CCCCII": "CC-CCII", "Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC"}
BASE_PREF = {"ct": "ct_roi", "camelyon": "camelyon_raw", "isic": "isic_raw", "fundus": "fundus_raw",
             "smdg": "smdg_raw", "cxr": "cxr_raw"}
C1_KINDS = ["ct", "smdg"]
C1_VARS = ["erm_all", "erm_all_w", "scope_all", "erm_drop", "erm_drop_w", "scope_drop"]
C1_REF = {"erm_all": "erm_rev", "erm_all_w": "erm_rev_w", "scope_all": "scope_rev"}
C1_PAIRS = [("scope_all", "erm_drop"), ("scope_all", "erm_drop_w"), ("erm_drop", "erm_all"),
            ("scope_drop", "scope_all"), ("scope_drop", "erm_drop")]
C2_VARS = ["erm_rev", "scope_rev", "combat_old", "combat_nc", "combat_cls"]
C2_PAIRS = [("scope_rev", "combat_cls"), ("combat_cls", "combat_nc"), ("combat_cls", "erm_rev")]


def mixed_sites(y, s):
    return {v for v in np.unique(s) if (pd.Series(y[s == v]).value_counts() >= M_GATE).sum() >= 2}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def boot(per, pairs):
    """Paired cluster bootstrap of the mean site AUC difference; per = {site: (y, groups, P, classes)}.
    The same resampled cases are used for every pair of the collection."""
    rng = np.random.default_rng(1)
    sites = list(per)
    inv = {v: np.unique(per[v][1], return_inverse=True)[1] for v in sites}
    bs = {pr: [] for pr in pairs}
    for _ in range(B):
        d = {pr: [] for pr in pairs}
        for v in sites:
            y, g, P, cl = per[v]; iv = inv[v]; k = iv.max() + 1
            cnt = np.bincount(rng.integers(0, k, k), minlength=k)
            idx = np.repeat(np.arange(len(y)), cnt[iv])
            if len(set(y[idx])) < 2:
                continue
            for a, b in pairs:
                d[(a, b)].append(mauc(y[idx], P[a][idx], cl) - mauc(y[idx], P[b][idx], cl))
        for pr in pairs:
            bs[pr].append(np.mean(d[pr]))
    rows = []
    for a, b in pairs:
        site = {v: mauc(per[v][0], per[v][2][a], per[v][3]) - mauc(per[v][0], per[v][2][b], per[v][3]) for v in sites}
        arr = np.asarray(bs[(a, b)]); p = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
        rows.append(dict(a=a, b=b, delta=float(np.mean(list(site.values()))), lo=np.percentile(arr, 2.5),
                         hi=np.percentile(arr, 97.5), p=max(min(p, 1.0), 1.0 / B), **{f"site_{v}": x for v, x in site.items()}))
    R = pd.DataFrame(rows); R["p_holm"] = holm(R.p.values)
    return R


def setup(kind):
    _, av, encs, _, _ = CFG[kind]
    F, y, s, g = load(kind, av, encs)
    groups = g if g is not None else np.arange(len(y)).astype(str)
    classes = sorted(set(y)); E = encs.split(",")
    fl = list(folds(y, s, TEST_MIN.get(kind, 0)))
    return F, y, s, groups, classes, E, fl


# ------------------------------------------------------------------ C1: training without single-class sources
def c1_fold(F, E, v, te, tr, y, s, classes):
    keep = mixed_sites(y[tr], s[tr])
    dropped = sorted(set(np.unique(s[tr])) - keep)
    trd = tr & np.isin(s, sorted(keep))
    P, W = {}, {}
    P["erm_all"], W["erm_all"] = layer(F, E, tr, te, y, s, classes, "erm", False)
    P["erm_all_w"], W["erm_all_w"] = layer(F, E, tr, te, y, s, classes, "erm", True)
    P["scope_all"], W["scope_all"] = layer(F, E, tr, te, y, s, classes, "srcnorm", True)
    P["erm_drop"], W["erm_drop"] = layer(F, E, trd, te, y, s, classes, "erm", False)
    P["erm_drop_w"], W["erm_drop_w"] = layer(F, E, trd, te, y, s, classes, "erm", True)
    P["scope_drop"], W["scope_drop"] = layer(F, E, trd, te, y, s, classes, "srcnorm", True)
    info = dict(site=v, dropped=";".join(dropped), n_train=int(tr.sum()), n_train_drop=int(trd.sum()),
                n_dropped=int(tr.sum() - trd.sum()),
                **{f"w_{k}_{e}": round(float(W[k][e]), 4) for k in ("scope_all", "scope_drop") for e in E})
    return v, P, info


def run_c1(kind):
    F, y, s, groups, classes, E, fl = setup(kind)
    out = Parallel(n_jobs=min(NJ, len(fl)))(delayed(c1_fold)(F, E, v, te, tr, y, s, classes) for v, te, tr in fl)
    ref = json.load(open(f"results/rev_{kind}.json"))
    rows, per, infos, chk = [], {}, [], []
    for (v, te, tr), (_, P, info) in zip(fl, out):
        sc = {k: score(y[te], p, classes) for k, p in P.items()}
        for k, m in C1_REF.items():
            chk.append(dict(analysis="c1", kind=kind, site=v, variant=k, ref=m, auc=sc[k]["auc"], auc_ref=ref[v][m]["auc"],
                            absdiff=abs(sc[k]["auc"] - ref[v][m]["auc"])))
        per[v] = (y[te], groups[te], P, classes); infos.append(info)
        rows.append(dict(kind=kind, site=v, n=int(te.sum()), **{k: sc[k]["auc"] for k in C1_VARS},
                         **{f"bacc_{k}": sc[k]["bacc"] for k in C1_VARS}))
        print(v, info["dropped"], {k: round(sc[k]["auc"], 4) for k in C1_VARS}, flush=True)
    C = pd.DataFrame(chk); C.to_csv(f"results/ctl_c1_{kind}_checks.csv", index=False)
    if C.absdiff.max() > 1e-3:
        print("SANITY CHECK FAILED: reference variants do not reproduce results/rev_%s.json" % kind, flush=True)
        print(C.to_string(), flush=True)
        sys.exit(2)
    os.makedirs("results/ctl_preds", exist_ok=True)
    for v, (yt, gt, P, cl) in per.items():
        np.savez_compressed(f"results/ctl_preds/c1_{kind}_{v}.npz", y=yt.astype(str), g=gt.astype(str),
                            classes=np.array(cl), **P)
    pd.DataFrame(rows).to_csv(f"results/ctl_c1_{kind}.csv", index=False)
    pd.DataFrame(infos).to_csv(f"results/ctl_c1_{kind}_folds.csv", index=False)
    R = boot(per, C1_PAIRS); R.insert(0, "kind", kind)
    R.to_csv(f"results/ctl_c1_{kind}_boot.csv", index=False)
    print(R[["a", "b", "delta", "lo", "hi", "p", "p_holm"]].round(4).to_string(), flush=True)


# ------------------------------------------------------------------ C2: ComBat with the class as a protected covariate
def eb(sd, it=30):
    """Parametric empirical-Bayes location and scale of one site (Johnson et al. 2007), as in baselines.t_combat."""
    n = len(sd)
    gh, dh = sd.mean(0), sd.var(0) + 1e-6
    gbar, t2 = gh.mean(), gh.var() + 1e-8
    m, v = dh.mean(), dh.var() + 1e-8
    a, b = (2 * v + m ** 2) / v, (m * v + m ** 3) / v
    g, d = gh.copy(), dh.copy()
    for _ in range(it):
        g = (t2 * n * gh + d * gbar) / (t2 * n + d)
        d = (0.5 * ((sd - g) ** 2).sum(0) + b) / (n / 2 + a - 1)
    return g, d


def combat_fit(Z, ytr, s_tr, use_cls):
    """neuroCombat-style ComBat on the training hospitals, optionally protecting the class effect.
    Returns the adjusted training data, a transform for an unlabelled hospital, and the design rank check."""
    sites = np.unique(s_tr)
    S = (s_tr[:, None] == sites[None, :]).astype(float)
    cls = sorted(set(ytr))
    M = (np.stack([(ytr == c).astype(float) for c in cls[1:]], 1) if use_cls and len(cls) > 1
         else np.zeros((len(ytr), 0)))
    X = np.hstack([S, M])
    full_rank = bool(np.linalg.matrix_rank(X) == X.shape[1])
    Bh = np.linalg.lstsq(X, Z, rcond=None)[0]
    grand = (S.sum(0) / len(Z)) @ Bh[:len(sites)]
    beta = Bh[len(sites):]
    vp = ((Z - X @ Bh) ** 2).mean(0) + 1e-8
    cterm = M @ beta if M.shape[1] else np.zeros_like(Z)
    sd = (Z - grand - cterm) / np.sqrt(vp)
    out = np.empty_like(Z)
    for v in sites:
        m = s_tr == v
        g, d = eb(sd[m])
        out[m] = (sd[m] - g) / np.sqrt(d) * np.sqrt(vp) + grand + cterm[m]
    tterm = M.mean(0) @ beta if M.shape[1] else np.zeros(Z.shape[1])   # class term at its training mean

    def apply(Zt):
        st = (Zt - grand - tterm) / np.sqrt(vp)
        g, d = eb(st)
        return (st - g) / np.sqrt(d) * np.sqrt(vp) + grand + tterm
    return out, apply, full_rank


def combat_expert(Xtr, ytr, s_tr, Xte, classes, use_cls):
    sc = StandardScaler().fit(Xtr); Z, Zt = sc.transform(Xtr), sc.transform(Xte)
    Zn, apply, full_rank = combat_fit(Z, ytr, s_tr, use_cls)
    clf = LogisticRegression(C=C_REG, max_iter=5000).fit(Zn, ytr, sample_weight=cell_weights(ytr, s_tr))
    out = np.full((len(Xte), len(classes)), -50.0)
    out[:, [classes.index(c) for c in clf.classes_]] = clf.predict_log_proba(apply(Zt))
    return out, full_rank


def c2_fold(F, E, v, te, tr, y, s, classes):
    P, ranks = {}, {}
    for name, use in (("combat_nc", False), ("combat_cls", True)):
        Ls = []
        for e in E:
            L, fr = combat_expert(F[e][tr], y[tr], s[tr], F[e][te], classes, use)
            Ls.append(L); ranks[f"{name}_{e}"] = fr
        P[name] = softmax_L(np.mean(Ls, 0))                 # equal expert weights, as the ComBat baseline
    return v, P, ranks


def run_c2(kind):
    F, y, s, groups, classes, E, fl = setup(kind)
    out = Parallel(n_jobs=min(NJ, len(fl)))(delayed(c2_fold)(F, E, v, te, tr, y, s, classes) for v, te, tr in fl)
    rows, per, infos, chk = [], {}, [], []
    for (v, te, tr), (_, P, ranks) in zip(fl, out):
        dr = np.load(f"results/rev_preds/{kind}_{v}.npz", allow_pickle=True)
        db = np.load(f"results/base_preds/{BASE_PREF[kind]}_{v}.npz", allow_pickle=True)
        assert (dr["y"].astype(str) == y[te]).all() and (db["y"].astype(str) == y[te]).all(), f"row mismatch {kind} {v}"
        P["erm_rev"], P["scope_rev"], P["combat_old"] = dr["erm_rev"], dr["scope_rev"], db["combat_ens"]
        sc = {k: score(y[te], P[k], classes) for k in C2_VARS}
        chk.append(dict(analysis="c2", kind=kind, site=v, variant="combat_nc", ref="combat_ens", auc=sc["combat_nc"]["auc"],
                        auc_ref=sc["combat_old"]["auc"], absdiff=abs(sc["combat_nc"]["auc"] - sc["combat_old"]["auc"])))
        per[v] = (y[te], groups[te], P, classes)
        infos.append(dict(site=v, all_full_rank=all(ranks.values()), **{f"rank_{k}": r for k, r in ranks.items()}))
        rows.append(dict(kind=kind, site=v, n=int(te.sum()), **{k: sc[k]["auc"] for k in C2_VARS},
                         **{f"bacc_{k}": sc[k]["bacc"] for k in C2_VARS}))
        print(v, {k: round(sc[k]["auc"], 4) for k in C2_VARS}, "full rank" if all(ranks.values()) else ranks, flush=True)
    os.makedirs("results/ctl_preds", exist_ok=True)
    for v, (yt, gt, P, cl) in per.items():
        np.savez_compressed(f"results/ctl_preds/c2_{kind}_{v}.npz", y=yt.astype(str), g=gt.astype(str),
                            classes=np.array(cl), **{k: P[k] for k in ("combat_nc", "combat_cls")})
    pd.DataFrame(chk).to_csv(f"results/ctl_c2_{kind}_checks.csv", index=False)
    pd.DataFrame(rows).to_csv(f"results/ctl_c2_{kind}.csv", index=False)
    pd.DataFrame(infos).to_csv(f"results/ctl_c2_{kind}_folds.csv", index=False)
    R = boot(per, C2_PAIRS); R.insert(0, "kind", kind)
    R.to_csv(f"results/ctl_c2_{kind}_boot.csv", index=False)
    print(R[["a", "b", "delta", "lo", "hi", "p", "p_holm"]].round(4).to_string(), flush=True)


# ------------------------------------------------------------------ statistics, macros and tables
MAC = {}
WD = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight",
      "9": "Nine"}


def mac(name, val):
    name = re.sub(r"[^A-Za-z0-9]", "", name)
    MAC["vc" + "".join(WD.get(c, c) for c in name)] = val


f3 = lambda x: f"{x:.3f}"
sg = lambda x: f"${x:+.3f}$"
pv = lambda p: "<0.001" if p < 0.001 else f"={p:.3f}"
pc = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
VT = {"erm_all": "ErmAll", "erm_all_w": "ErmAllW", "scope_all": "ScopeAll", "erm_drop": "ErmDrop",
      "erm_drop_w": "ErmDropW", "scope_drop": "ScopeDrop", "erm_rev": "Erm", "scope_rev": "Scope",
      "combat_old": "CombatOld", "combat_nc": "CombatNc", "combat_cls": "CombatCls"}
PK = {("scope_all", "erm_drop"): "ScopeVsErmDrop", ("scope_all", "erm_drop_w"): "ScopeVsErmDropW",
      ("erm_drop", "erm_all"): "ErmDropVsErmAll", ("scope_drop", "scope_all"): "ScopeDropVsScopeAll",
      ("scope_drop", "erm_drop"): "ScopeDropVsErmDrop", ("scope_rev", "combat_cls"): "ScopeVsCombatCls",
      ("combat_cls", "combat_nc"): "CombatClsVsNc", ("combat_cls", "erm_rev"): "CombatClsVsErm"}
PNAME = {("scope_all", "erm_drop"): "SCOPE-v2 $-$ ERM, two-class sources only",
         ("scope_all", "erm_drop_w"): "SCOPE-v2 $-$ ERM with weights, two-class sources only",
         ("erm_drop", "erm_all"): "ERM, two-class sources only $-$ ERM",
         ("scope_drop", "scope_all"): "SCOPE-v2, two-class sources only $-$ SCOPE-v2",
         ("scope_drop", "erm_drop"): "SCOPE-v2 $-$ ERM, both on two-class sources only"}


def cell(r):
    star = "$^{*}$" if r.p_holm < 0.05 else ""
    return f"{sg(r.delta)}{star} [{sg(r.lo)}, {sg(r.hi)}]"


def stats():
    checks = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/ctl_c*_checks.csv"))], ignore_index=True)
    checks.to_csv("results/ctl_checks.csv", index=False)
    print(checks.groupby(["analysis", "kind", "variant"]).absdiff.max().round(5).to_string(), flush=True)
    # ---- C1
    c1 = {}
    for kind in C1_KINDS:
        f = f"results/ctl_c1_{kind}.csv"
        if not os.path.exists(f):
            continue
        A, R, Fo = pd.read_csv(f), pd.read_csv(f"results/ctl_c1_{kind}_boot.csv"), pd.read_csv(f"results/ctl_c1_{kind}_folds.csv")
        c1[kind] = (A, R); t = TAG[kind]
        for v in C1_VARS:
            mac(f"{t}{VT[v]}Auc", f3(A[v].mean())); mac(f"{t}{VT[v]}Bacc", f3(A[f"bacc_{v}"].mean()))
        for _, r in R.iterrows():
            k = PK[(r.a, r.b)]
            mac(f"{t}{k}Delta", sg(r.delta)); mac(f"{t}{k}Lo", sg(r.lo)); mac(f"{t}{k}Hi", sg(r.hi)); mac(f"{t}{k}P", pv(r.p_holm))
            for c in R.columns:
                if c.startswith("site_") and pd.notna(r[c]):
                    mac(f"{t}{k}Site{c[5:]}", sg(r[c]))
        mac(f"{t}NDropMax", str(int(Fo.n_dropped.max()))); mac(f"{t}NDropMin", str(int(Fo.n_dropped.min())))
        mac(f"{t}NSites", str(len(A)))
        r1 = R[(R.a == "scope_all") & (R.b == "erm_drop")].iloc[0]
        mac(f"{t}Reproduced", "yes" if r1.p_holm >= 0.05 else ("no" if r1.delta > 0 else "reversed"))
    if c1:
        with open("tables/sup_ctl_c1.tex", "w") as f:
            f.write("\\begin{tabular}{lrrrr}\n\\toprule\n")
            f.write("Held-out hospital & ERM & ERM, two-class & SCOPE-v2 & SCOPE-v2, two-class \\\\\n\\midrule\n")
            for i, (kind, (A, R)) in enumerate(c1.items()):
                if i:
                    f.write("\\midrule\n")
                if kind == "ct":
                    f.write(f"\\multicolumn{{5}}{{l}}{{\\emph{{{NAME[kind]}}}}} \\\\\n")
                    for _, a in A.sort_values("site").iterrows():
                        f.write(f"{SITE_NM.get(a.site, a.site)} & " + " & ".join(f3(a[v]) for v in ("erm_all", "erm_drop", "scope_all", "scope_drop")) + " \\\\\n")
                    f.write("Mean & " + " & ".join(f3(A[v].mean()) for v in ("erm_all", "erm_drop", "scope_all", "scope_drop")) + " \\\\\n")
                else:
                    f.write(f"{NAME[kind]}, mean of {len(A)} & " + " & ".join(f3(A[v].mean()) for v in ("erm_all", "erm_drop", "scope_all", "scope_drop")) + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n\n")
            ks = list(c1)
            f.write("\\begin{tabular}{l" + "l" * len(ks) + "}\n\\toprule\nDifference in mean AUC & " + " & ".join(NAME[k] for k in ks) + " \\\\\n\\midrule\n")
            for pr in C1_PAIRS:
                cells = [cell(c1[k][1][(c1[k][1].a == pr[0]) & (c1[k][1].b == pr[1])].iloc[0]) for k in ks]
                f.write(f"{PNAME[pr]} & " + " & ".join(cells) + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
    # ---- C2
    c2 = {}
    for kind in KINDS:
        f = f"results/ctl_c2_{kind}.csv"
        if not os.path.exists(f):
            continue
        A, R, Fo = pd.read_csv(f), pd.read_csv(f"results/ctl_c2_{kind}_boot.csv"), pd.read_csv(f"results/ctl_c2_{kind}_folds.csv")
        c2[kind] = (A, R); t = TAG[kind]
        for v in C2_VARS:
            mac(f"{t}{VT[v]}Auc", f3(A[v].mean())); mac(f"{t}{VT[v]}Bacc", f3(A[f"bacc_{v}"].mean()))
        for _, r in R.iterrows():
            k = PK[(r.a, r.b)]
            mac(f"{t}{k}Delta", sg(r.delta)); mac(f"{t}{k}Lo", sg(r.lo)); mac(f"{t}{k}Hi", sg(r.hi)); mac(f"{t}{k}P", pv(r.p_holm))
        mac(f"{t}CombatFullRank", "yes" if Fo.all_full_rank.all() else "no")
        mac(f"{t}CombatNcOldMaxDiff", f3((A.combat_nc - A.combat_old).abs().max()))
    if c2:
        sig_pos = [NAME[k] for k, (A, R) in c2.items() if ((R.a == "scope_rev") & (R.b == "combat_cls") & (R.p_holm < 0.05) & (R.delta > 0)).any()]
        sig_neg = [NAME[k] for k, (A, R) in c2.items() if ((R.a == "scope_rev") & (R.b == "combat_cls") & (R.p_holm < 0.05) & (R.delta < 0)).any()]
        mac("TwoNScopeBetter", str(len(sig_pos))); mac("TwoNScopeWorse", str(len(sig_neg))); mac("TwoNColl", str(len(c2)))
        mac("TwoScopeBetterList", ", ".join(sig_pos) if sig_pos else "none"); mac("TwoScopeWorseList", ", ".join(sig_neg) if sig_neg else "none")
        with open("tables/sup_ctl_c2.tex", "w") as f:
            f.write("\\begin{tabular}{lrrrrll}\n\\toprule\n")
            f.write("Data & SCOPE-v2 & ComBat & ComBat, same code & ComBat, class-protected & $\\Delta$ SCOPE-v2 $-$ class-protected & $p$ \\\\\n\\midrule\n")
            for kind, (A, R) in c2.items():
                r = R[(R.a == "scope_rev") & (R.b == "combat_cls")].iloc[0]
                f.write(f"{NAME[kind]} & " + " & ".join(f3(A[v].mean()) for v in ("scope_rev", "combat_old", "combat_nc", "combat_cls"))
                        + f" & {sg(r.delta)} [{sg(r.lo)}, {sg(r.hi)}] & {pc(r.p_holm)} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
        print(pd.concat([R.assign(kind=k) for k, (A, R) in c2.items()])[["kind", "a", "b", "delta", "lo", "hi", "p_holm"]].round(4).to_string())
    with open("tables/numbers_ctl.tex", "w") as f:
        for k in sorted(MAC):
            f.write(f"\\newcommand{{\\{k}}}{{{MAC[k]}}}\n")
    print("macros", len(MAC), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "c1":
        run_c1(sys.argv[2])
    elif sys.argv[1] == "c2":
        run_c2(sys.argv[2])
    elif sys.argv[1] == "stats":
        stats()
